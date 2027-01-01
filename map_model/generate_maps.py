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
import contextlib
import glob
import json
import os
import queue
import random
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from functools import partial
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from ._lifecycle import (
    arm_parent_exit_watchdog,
    ensure_win32_process_job,
    is_shutting_down,
    poll_child_process,
    request_shutdown,
    spawn_child_process,
    stop_child_process,
    terminate_registered_children,
)
from .parse_save import is_valid_map_file, parse_save_file, save_parsed_map
from .taxonomy import PAD_SIZE, TAXONOMY_HASH, get_shard_spec


@contextlib.contextmanager
def _host_port_lock(coord_port: int = 11018) -> Iterator[None]:
    """Cross-platform, TMPDIR-independent host-wide lock via exclusive loopback socket."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        # On Windows, SO_EXCLUSIVEADDRUSE prevents shared port rebinding
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind(("127.0.0.1", coord_port))
        sock.listen(1)
    except OSError as exc:
        sock.close()
        raise RuntimeError(
            f"Another map generator already holds host port-coordination lock 127.0.0.1:{coord_port}."
        ) from exc
    try:
        yield
    finally:
        sock.close()

DEFAULT_DST_MAC = Path.home() / (
    "Library/Application Support/Steam/steamapps/common/"
    "Don't Starve Together/dontstarve_steam.app/Contents/MacOS/"
    "dontstarve_dedicated_server_nullrenderer"
)
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / ".local" / "map_dataset"


def resolve_dst_server_bin() -> Path:
    env_dir = (os.environ.get("DST_GAME_DIR") or "").strip()
    rel_candidates = (
        "dontstarve_steam.app/Contents/MacOS/dontstarve_dedicated_server_nullrenderer",
        "bin64/dontstarve_dedicated_server_nullrenderer_x64.exe",
        "bin/dontstarve_dedicated_server_nullrenderer.exe",
        "bin/dontstarve_dedicated_server_nullrenderer",
    )
    if env_dir:
        base = Path(env_dir)
        for rel in rel_candidates:
            cand = base / rel
            if cand.is_file():
                return cand
        raise FileNotFoundError(
            f"DST_GAME_DIR={env_dir!r} does not contain a supported "
            "dontstarve_dedicated_server_nullrenderer binary."
        )
    if os.name == "nt":
        prog_x86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        win_base = prog_x86 / "Steam" / "steamapps" / "common" / "Don't Starve Together"
        for rel in rel_candidates[1:]:
            cand = win_base / rel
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
    tmp_parent: Path,
    shard: str,
    port: int,
    timeout_sec: float = 90.0,
    *,
    on_save: Optional[Callable[[Path], str]] = None,
) -> Tuple[bool, float, str]:
    """Consume one offline save before cleanup. The default consumer writes an NPZ."""
    if is_shutting_down():
        return False, 0.0, "shutdown requested"
    spec = get_shard_spec(shard)
    tmp_root = Path(tempfile.mkdtemp(prefix=f"_tmp_{spec.shard}_", dir=str(tmp_parent)))
    t0 = time.monotonic()
    proc: Optional[subprocess.Popen] = None
    try:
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

        proc = spawn_child_process(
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
            return False, time.monotonic() - t0, "shutdown requested"

        if saved_file is None:
            return False, time.monotonic() - t0, "worldgen did not produce a save file"

        if on_save is not None:
            info = on_save(saved_file)
            return True, time.monotonic() - t0, info

        parsed = parse_save_file(saved_file, shard=spec.shard)
        if is_shutting_down():
            return False, time.monotonic() - t0, "shutdown requested"
        if parsed.width > PAD_SIZE or parsed.height > PAD_SIZE:
            return False, time.monotonic() - t0, f"oversized worldgen outlier {parsed.width}x{parsed.height} > {PAD_SIZE}"
        save_parsed_map(parsed, out_path)
        return True, time.monotonic() - t0, f"{parsed.width}x{parsed.height} pois={len(parsed.poi_coords)}"
    except Exception as exc:
        return False, time.monotonic() - t0, f"error: {exc}"
    finally:
        if proc is not None:
            stop_child_process(proc, graceful_timeout=0.0)
        shutil.rmtree(tmp_root, ignore_errors=True)


def write_splits(
    dataset_dir: Path,
    seed: int = 1337,
    required_shards: Sequence[str] = (),
) -> Path:
    """Create shard-independent deterministic 90/5/5 train/val/test split manifests."""
    splits: Dict[str, object] = {"taxonomy_hash": TAXONOMY_HASH}
    for shard in ("surface", "caves"):
        shard_dir = dataset_dir / shard
        files = (
            sorted(
                p.name
                for p in shard_dir.glob("map_*.npz")
                if is_valid_map_file(p, shard)
            )
            if shard_dir.is_dir()
            else []
        )
        if not files:
            if shard in required_shards:
                raise ValueError(f"Required shard {shard!r} has no valid maps in {shard_dir}.")
            continue
        if len(files) < 3:
            raise ValueError(
                f"Shard {shard!r} has only {len(files)} valid maps; at least 3 required for train/val/test splits."
            )
        # Shard-independent RNG so adding maps to one shard never shifts another shard's holdout
        rng = random.Random(f"{seed}:{shard}")
        shuffled = list(files)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_val = max(1, int(round(n * 0.05))) if n >= 10 else 1
        n_test = max(1, int(round(n * 0.05))) if n >= 10 else 1
        n_train = n - n_val - n_test
        if n_train < 1 or n_val < 1 or n_test < 1:
            raise ValueError(f"Invalid split cardinalities for {shard!r}: n={n}")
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
    *,
    on_save: Optional[Callable[[Path], str]] = None,
) -> int:
    ensure_win32_process_job()
    shard_dir = dataset_dir / shard
    if on_save is None:
        shard_dir.mkdir(parents=True, exist_ok=True)
        todo = [
            idx
            for idx in range(count)
            if not is_valid_map_file(shard_dir / f"map_{idx:05d}.npz", shard)
        ]
        generate = generate_one_map
    else:
        # Cached NPZs have already discarded the original entity positions.
        todo = list(range(count))
        generate = partial(generate_one_map, on_save=on_save)
    already = count - len(todo)
    if not todo:
        print(f"[{shard}] All {count} valid maps already exist in {shard_dir}.")
        return 0

    # LAN-only DST servers strictly require server_port in [10998, 11018].
    # Cap workers to 16 so ports [11002..11017] stay unique and avoid 10999/11000.
    workers = max(1, min(workers, 16, len(todo)))
    slot_pool: "queue.Queue[int]" = queue.Queue()
    for s in range(workers):
        slot_pool.put(s)

    print(
        f"[{shard}] Generating {len(todo)} maps ({already} already valid) "
        f"with {workers} parallel workers..."
    )
    t_start = time.monotonic()
    completed = 0
    failed = 0

    def _run_idx(idx: int) -> Tuple[int, bool, float, str]:
        if is_shutting_down():
            return idx, False, 0.0, "shutdown requested"
        slot = slot_pool.get()
        try:
            port = 11002 + slot
            out_path = shard_dir / f"map_{idx:05d}.npz"
            dt = 0.0
            info = ""
            for attempt in range(3):
                if is_shutting_down():
                    return idx, False, dt, "shutdown requested"
                ok, dt, info = generate(dst_bin, out_path, dataset_dir, shard, port)
                if ok:
                    return idx, True, dt, info
                if attempt < 2:
                    print(f"[{shard}] retrying map_{idx:05d}: {info}", file=sys.stderr)
            return idx, False, dt, info
        finally:
            slot_pool.put(slot)

    # Manage one-shot signal handling and guaranteed pool draining directly in
    # this function frame (no contextlib.__exit__ forwarding boundary). Because
    # `_handler` latches `interrupted = True` before raising (at most one
    # signal-driven raise across the entire lifecycle), the nested `try/finally`
    # guarantees that even an ordinary exception followed by a first SIGINT on
    # the very first bytecode of inner `finally` still completes `_drain_until_done()`
    # inside outer `finally` before restoring handlers or releasing `_host_port_lock()`.
    saved_handlers: Dict[int, object] = {}
    sig_state: Dict[str, object] = {
        "submitting": True,
        "interrupted": False,
        "first_sig": None,
        "drained": False,
    }
    completed_cleanly = False
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)

    def _drain_until_done() -> None:
        sig_state["interrupted"] = True
        request_shutdown()
        while True:
            try:
                terminate_registered_children()
                pool.shutdown(wait=True, cancel_futures=True)
                sig_state["drained"] = True
                return
            except (KeyboardInterrupt, SystemExit):
                sig_state["interrupted"] = True
                continue

    try:
        if threading.current_thread() is threading.main_thread():
            def _handler(signum: int, _frame: object) -> None:
                if sig_state["interrupted"]:
                    return None
                if sig_state["submitting"]:
                    if sig_state["first_sig"] is None:
                        sig_state["first_sig"] = signum
                    return None
                sig_state["interrupted"] = True
                if signum == signal.SIGINT:
                    raise KeyboardInterrupt()
                raise SystemExit(128 + signum)

            for sig_name in ("SIGINT", "SIGTERM", "SIGHUP"):
                sig = getattr(signal, sig_name, None)
                if sig is None:
                    continue
                prev = signal.getsignal(sig)
                if prev == signal.SIG_IGN:
                    continue
                saved_handlers[sig] = prev
                signal.signal(sig, _handler)

        try:
            futures = [pool.submit(_run_idx, idx) for idx in todo]
            if sig_state["first_sig"] is not None:
                sig_state["interrupted"] = True
                sig_state["submitting"] = False
                first_sig = int(sig_state["first_sig"])
                if first_sig == signal.SIGINT:
                    raise KeyboardInterrupt()
                raise SystemExit(128 + first_sig)
            sig_state["submitting"] = False
            if sig_state["first_sig"] is not None and not sig_state["interrupted"]:
                sig_state["interrupted"] = True
                first_sig = int(sig_state["first_sig"])
                if first_sig == signal.SIGINT:
                    raise KeyboardInterrupt()
                raise SystemExit(128 + first_sig)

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
            completed_cleanly = True
        finally:
            if completed_cleanly:
                sig_state["interrupted"] = True
                pool.shutdown(wait=True)
                sig_state["drained"] = True
            else:
                _drain_until_done()
    finally:
        if not sig_state["drained"]:
            _drain_until_done()
        for sig, handler in saved_handlers.items():
            signal.signal(sig, handler)
    return failed


def main(argv: Optional[Sequence[str]] = None) -> int:
    arm_parent_exit_watchdog()
    prev_handlers: Dict[int, object] = {}
    if threading.current_thread() is threading.main_thread():
        def _raise_term(signum: int, _frame: object) -> None:
            raise SystemExit(128 + signum)

        for sig_name in ("SIGTERM", "SIGHUP"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _raise_term)
    try:
        parser = argparse.ArgumentParser(description="Generate DST Overworld & Caves map dataset.")
        parser.add_argument("--shard", choices=("surface", "caves", "both"), default="both")
        parser.add_argument("--count", type=int, default=5000, help="Maps per shard.")
        parser.add_argument("--workers", type=int, default=12, help="Parallel DST worldgen workers.")
        parser.add_argument("--out-dir", type=Path, default=DEFAULT_DATASET_DIR)
        parser.add_argument("--smoke", action="store_true", help="Generate 20 maps per shard for smoke verification.")
        args = parser.parse_args(argv)

        count = 20 if args.smoke else args.count
        if count < 3:
            print(f"--count must be at least 3 (got {count}).", file=sys.stderr)
            return 1
        workers = min(args.workers, count)
        dst_bin = resolve_dst_server_bin()
        args.out_dir.mkdir(parents=True, exist_ok=True)

        try:
            with _host_port_lock():
                total_failed = 0
                shards = ("surface", "caves") if args.shard == "both" else (args.shard,)
                for shard in shards:
                    total_failed += generate_shard(dst_bin, args.out_dir, shard, count, workers)

                if total_failed > 0:
                    print(f"Generation incomplete: {total_failed} map(s) failed after retries.", file=sys.stderr)
                    return 1

                splits_path = write_splits(args.out_dir, required_shards=shards)
                print(f"Wrote splits manifest to {splits_path}")
                return 0
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1
    finally:
        terminate_registered_children()
        for sig, handler in prev_handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
