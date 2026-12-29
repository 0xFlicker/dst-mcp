"""Parallel offline DST worldgen dataset generator for MapUNet v3.

Writes strictly into an isolated v3 dataset directory (default `.local/map_dataset_v3`)
so v2 datasets (`.local/map_dataset`) are never overwritten. Also supports
`--from-raw-dir <dir>` to extract v3 `.npz` tensors directly from pre-saved raw
`0000000002` / `save_*.lua` files without running worldgen.

Usage:
  python -m map_model.v3.generate_maps --shard both --count 5000 --workers 16
  python -m map_model.v3.generate_maps --shard both --from-raw-dir ~/dst-mcp-map-v3/probe_saves --out-dir ~/dst-mcp-map-v3/probe_npz
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import gzip
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .._lifecycle import (
    arm_parent_exit_watchdog,
    ensure_win32_process_job,
    is_shutting_down,
    poll_child_process,
    spawn_child_process,
    stop_child_process,
    terminate_registered_children,
)
from ..generate_maps import _host_port_lock, resolve_dst_server_bin
from .parse_save import is_valid_map_file_v3, parse_save_file_v3, save_parsed_map_v3
from .taxonomy import PAD_SIZE, TAXONOMY_HASH_V3, get_shard_spec_v3

DEFAULT_DATASET_DIR_V3 = Path(__file__).resolve().parent.parent.parent / ".local" / "map_dataset_v3"


def _save_raw_gz(src_path: Path, dst_gz: Path) -> None:
    """Atomically gzip-compress a raw `0000000002` save into `dst_gz`."""
    dst_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_gz.with_name(dst_gz.name + ".tmp")
    with src_path.open("rb") as f_in, gzip.open(tmp, "wb", compresslevel=6) as f_out:
        shutil.copyfileobj(f_in, f_out, length=256 * 1024)
    tmp.replace(dst_gz)


def _seed_record(npz_name: str, shard: str, seed: str, width: int, height: int) -> Dict[str, object]:
    return {
        "file": npz_name,
        "shard": shard,
        "seed": seed,
        "width": int(width),
        "height": int(height),
    }


def write_seeds_jsonl_v3(dataset_dir: Path, shard: str) -> Path:
    """Write a deterministic sorted `<dataset_dir>/<shard>/seeds.jsonl` manifest."""
    shard_dir = dataset_dir / shard
    out = shard_dir / "seeds.jsonl"
    lines: List[str] = []
    for p in sorted(shard_dir.glob("map_*.npz")):
        if not is_valid_map_file_v3(p, shard):
            continue
        with np.load(p, allow_pickle=False) as d:
            seed = str(d["seed"]) if "seed" in d else ""
            rec = _seed_record(p.name, shard, seed, int(d["width"]), int(d["height"]))
            lines.append(json.dumps(rec))
    tmp = out.with_suffix(".tmp.jsonl")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    tmp.replace(out)
    return out


def generate_one_map_v3(
    dst_bin: Path,
    out_path: Path,
    tmp_parent: Path,
    shard: str,
    port: int,
    timeout_sec: float = 90.0,
    raw_gz_path: Optional[Path] = None,
) -> Tuple[bool, float, str, Optional[Dict[str, object]]]:
    if is_shutting_down():
        return False, 0.0, "shutdown requested", None
    spec = get_shard_spec_v3(shard)
    tmp_root = Path(tempfile.mkdtemp(prefix=f"_tmp_v3_{spec.shard}_", dir=str(tmp_parent)))
    t0 = time.monotonic()
    proc: Optional[subprocess.Popen] = None
    try:
        cluster_dir = tmp_root / "dst-gen" / "MapGenV3"
        shard_dir = cluster_dir / "Master"
        shard_dir.mkdir(parents=True, exist_ok=True)

        (cluster_dir / "cluster.ini").write_text(
            "[GAMEPLAY]\n"
            "game_mode = survival\n"
            "max_players = 1\n"
            "pvp = false\n"
            "[NETWORK]\n"
            "cluster_name = MapGenV3\n"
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

        proc = spawn_child_process(
            [
                str(dst_bin),
                "-persistent_storage_root",
                str(tmp_root),
                "-conf_dir",
                "dst-gen",
                "-cluster",
                "MapGenV3",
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
            start_new_session=(os.name != "nt"),
            _popen=subprocess.Popen,
        )

        saved_file: Optional[Path] = None
        pattern = str(shard_dir / "save" / "session" / "*" / "000000*.meta")
        while time.monotonic() - t0 < timeout_sec:
            if is_shutting_down():
                break
            metas = glob.glob(pattern)
            if metas:
                cand = Path(metas[0][:-5])
                if cand.is_file() and cand.stat().st_size > 100_000:
                    saved_file = cand
                    break
            if poll_child_process(proc) is not None:
                metas = glob.glob(pattern)
                if metas:
                    cand = Path(metas[0][:-5])
                    if cand.is_file() and cand.stat().st_size > 100_000:
                        saved_file = cand
                break
            time.sleep(0.15)

        stop_child_process(proc, graceful_timeout=0.0 if is_shutting_down() else 5.0)
        if is_shutting_down():
            return False, time.monotonic() - t0, "shutdown requested", None
        if saved_file is None:
            return False, time.monotonic() - t0, "worldgen did not produce a save file", None

        parsed = parse_save_file_v3(saved_file, shard=spec.shard)
        if parsed.width > PAD_SIZE or parsed.height > PAD_SIZE:
            return (
                False,
                time.monotonic() - t0,
                f"oversized worldgen outlier {parsed.width}x{parsed.height} > {PAD_SIZE}",
                None,
            )
        if not parsed.seed:
            return False, time.monotonic() - t0, "missing meta.seed in generated save", None
        if raw_gz_path is not None:
            _save_raw_gz(saved_file, raw_gz_path)
        save_parsed_map_v3(parsed, out_path)
        rec = _seed_record(out_path.name, spec.shard, parsed.seed, parsed.width, parsed.height)
        return (
            True,
            time.monotonic() - t0,
            f"{parsed.width}x{parsed.height} seed={parsed.seed} pois={len(parsed.poi_coords)}",
            rec,
        )
    except Exception as exc:
        return False, time.monotonic() - t0, f"error: {exc}", None
    finally:
        if proc is not None:
            stop_child_process(proc, graceful_timeout=0.0)
        shutil.rmtree(tmp_root, ignore_errors=True)


def write_splits_v3(
    dataset_dir: Path,
    seed: int = 1337,
    required_shards: Sequence[str] = (),
) -> Path:
    splits: Dict[str, object] = {"taxonomy_hash": TAXONOMY_HASH_V3, "format_version": 3}
    for shard in ("surface", "caves"):
        shard_dir = dataset_dir / shard
        files = (
            sorted(
                p.name
                for p in shard_dir.glob("map_*.npz")
                if is_valid_map_file_v3(p, shard)
            )
            if shard_dir.is_dir()
            else []
        )
        if not files:
            if shard in required_shards:
                raise ValueError(f"Required shard {shard!r} has no valid v3 maps in {shard_dir}.")
            continue
        if len(files) < 3:
            raise ValueError(f"Shard {shard!r} has only {len(files)} valid v3 maps; >=3 required.")
        rng = random.Random(f"{seed}:{shard}")
        shuffled = list(files)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_val = max(1, int(round(n * 0.05))) if n >= 10 else 1
        n_test = max(1, int(round(n * 0.05))) if n >= 10 else 1
        n_train = n - n_val - n_test
        splits[shard] = {
            "train": sorted(shuffled[:n_train]),
            "val": sorted(shuffled[n_train : n_train + n_val]),
            "test": sorted(shuffled[n_train + n_val :]),
        }
    out = dataset_dir / "splits.json"
    out.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    return out


def extract_from_raw_dir_v3(
    raw_dir: Path, out_dir: Path, shard: str, workers: int = 8
) -> int:
    src_dir = raw_dir / shard
    raw_files = sorted(
        p for p in src_dir.iterdir() if p.is_file() and not p.name.endswith(".meta") and not p.name.startswith(".")
    )
    if not raw_files:
        raise FileNotFoundError(f"No raw save files found in {src_dir}")
    dst_dir = out_dir / shard
    dst_dir.mkdir(parents=True, exist_ok=True)

    def _parse_one(pair: Tuple[int, Path]) -> Tuple[int, bool, str]:
        idx, fp = pair
        out_path = dst_dir / f"map_{idx:05d}.npz"
        try:
            parsed = parse_save_file_v3(fp, shard=shard)
            if parsed.width > PAD_SIZE or parsed.height > PAD_SIZE:
                return idx, False, f"oversized {parsed.width}x{parsed.height}"
            save_parsed_map_v3(parsed, out_path)
            return idx, True, f"{parsed.width}x{parsed.height} pois={len(parsed.poi_coords)}"
        except Exception as exc:
            return idx, False, str(exc)

    ok_cnt = 0
    fail_cnt = 0
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, len(raw_files)))) as pool:
        for idx, ok, info in pool.map(_parse_one, enumerate(raw_files)):
            if ok:
                ok_cnt += 1
            else:
                fail_cnt += 1
                print(f"[{shard}] SKIP/FAIL raw #{idx}: {info}", file=sys.stderr)
    seeds_path = write_seeds_jsonl_v3(out_dir, shard)
    print(
        f"[{shard}] Extracted {ok_cnt}/{len(raw_files)} v3 maps (skipped/failed={fail_cnt}) "
        f"in {time.monotonic() - t0:.1f}s -> {dst_dir} (seeds: {seeds_path.name})",
        flush=True,
    )
    return fail_cnt


def generate_shard_v3(
    dst_bin: Path,
    dataset_dir: Path,
    shard: str,
    count: int,
    workers: int,
    *,
    keep_raw_gz: bool = False,
) -> int:
    ensure_win32_process_job()
    shard_dir = dataset_dir / shard
    shard_dir.mkdir(parents=True, exist_ok=True)
    raw_gz_dir = (dataset_dir / "raw_gz" / shard) if keep_raw_gz else None
    if raw_gz_dir is not None:
        raw_gz_dir.mkdir(parents=True, exist_ok=True)

    def _is_done(idx: int) -> bool:
        npz = shard_dir / f"map_{idx:05d}.npz"
        if not is_valid_map_file_v3(npz, shard, require_seed=True):
            return False
        if raw_gz_dir is not None:
            gz = raw_gz_dir / f"map_{idx:05d}.lua.gz"
            if not (gz.is_file() and gz.stat().st_size > 10_000):
                return False
        return True

    todo = [idx for idx in range(count) if not _is_done(idx)]
    already = count - len(todo)
    if not todo:
        write_seeds_jsonl_v3(dataset_dir, shard)
        print(f"[{shard}] All {count} valid v3 maps already exist in {shard_dir}.")
        return 0

    workers = max(1, min(workers, 16, len(todo)))
    slot_pool: "queue.Queue[int]" = queue.Queue()
    for s in range(workers):
        slot_pool.put(s)

    seeds_path = shard_dir / "seeds.jsonl"
    seeds_lock = threading.Lock()
    print(
        f"[{shard}] Generating {len(todo)} v3 maps ({already} already valid, "
        f"hash={TAXONOMY_HASH_V3}, keep_raw_gz={keep_raw_gz}) with {workers} parallel workers...",
        flush=True,
    )
    t_start = time.monotonic()
    completed = 0
    failed = 0

    def _run_idx(idx: int) -> Tuple[int, bool, float, str, Optional[Dict[str, object]]]:
        slot = slot_pool.get()
        try:
            port = 11002 + slot
            out_path = shard_dir / f"map_{idx:05d}.npz"
            gz_path = (raw_gz_dir / f"map_{idx:05d}.lua.gz") if raw_gz_dir is not None else None
            dt, info, rec = 0.0, "", None
            for _ in range(3):
                ok, dt, info, rec = generate_one_map_v3(
                    dst_bin, out_path, dataset_dir, shard, port, raw_gz_path=gz_path
                )
                if ok:
                    return idx, True, dt, info, rec
            return idx, False, dt, info, None
        finally:
            slot_pool.put(slot)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_idx, idx) for idx in todo]
        for fut in concurrent.futures.as_completed(futures):
            idx, ok, _dt, info, rec = fut.result()
            if ok:
                completed += 1
                if rec is not None:
                    with seeds_lock, seeds_path.open("a", encoding="utf-8") as sf:
                        sf.write(json.dumps(rec) + "\n")
            else:
                failed += 1
                print(f"[{shard}] FAILED map_{idx:05d}: {info}", file=sys.stderr)
            done = completed + failed
            if done % max(1, min(25, len(todo) // 10 or 1)) == 0 or done == len(todo):
                elapsed = time.monotonic() - t_start
                rate = done / max(elapsed, 1e-3)
                eta = (len(todo) - done) / max(rate, 1e-3)
                print(
                    f"[{shard}] {already + completed}/{count} ok (failed={failed}) "
                    f"| {rate:.2f} maps/s | ETA {eta / 60:.1f} min",
                    flush=True,
                )
    write_seeds_jsonl_v3(dataset_dir, shard)
    return failed


def main(argv: Optional[Sequence[str]] = None) -> int:
    arm_parent_exit_watchdog()
    try:
        parser = argparse.ArgumentParser(description="Generate or extract MapUNet v3 dataset.")
        parser.add_argument("--shard", choices=("surface", "caves", "both"), default="both")
        parser.add_argument("--count", type=int, default=5000)
        parser.add_argument("--workers", type=int, default=16)
        parser.add_argument("--out-dir", type=Path, default=DEFAULT_DATASET_DIR_V3)
        parser.add_argument(
            "--keep-raw-gz",
            action="store_true",
            help="Preserve gzipped raw saves under <out_dir>/raw_gz/<shard>/map_XXXXX.lua.gz for future re-extraction.",
        )
        parser.add_argument(
            "--from-raw-dir",
            type=Path,
            default=None,
            help="Parse existing plain or .gz raw saves under <dir>/{surface,caves}/ instead of running worldgen.",
        )
        args = parser.parse_args(argv)
        shards = ("surface", "caves") if args.shard == "both" else (args.shard,)
        args.out_dir.mkdir(parents=True, exist_ok=True)

        if args.from_raw_dir is not None:
            for shard in shards:
                extract_from_raw_dir_v3(args.from_raw_dir, args.out_dir, shard, workers=args.workers)
            splits_path = write_splits_v3(args.out_dir, required_shards=shards)
            print(f"Wrote v3 splits manifest to {splits_path}", flush=True)
            return 0

        dst_bin = resolve_dst_server_bin()
        with _host_port_lock():
            total_failed = 0
            for shard in shards:
                total_failed += generate_shard_v3(
                    dst_bin,
                    args.out_dir,
                    shard,
                    args.count,
                    args.workers,
                    keep_raw_gz=args.keep_raw_gz,
                )
            if total_failed > 0:
                print(f"v3 generation finished with {total_failed} failed map(s).", file=sys.stderr)
                return 1
            splits_path = write_splits_v3(args.out_dir, required_shards=shards)
            print(f"Wrote v3 splits manifest to {splits_path}", flush=True)
            return 0
    finally:
        terminate_registered_children()


if __name__ == "__main__":
    raise SystemExit(main())
