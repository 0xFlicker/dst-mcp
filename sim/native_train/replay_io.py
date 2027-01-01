"""dst-viewer compact v2 telemetry sidecars (`.rl.jsonl.zst` / `.rl.jsonl.gz` / `.rl.jsonl`).

Step t describes the decision at tick ticks_per_step * t.
The reward belongs to the ensuing transition. Nothing in the actor observation
identifies hidden GUIDs, the server's Charlie timer, or the RPC queue.
"""

from __future__ import annotations

from contextlib import contextmanager
import gzip
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from . import ARG_SLICES, ENT_END, ENT_FEAT, IDS, INV_END, MASKS, OBS, SELF_END, VERB_NAMES

TELEMETRY_SCHEMA = "dst_native_v1_telemetry"
TELEMETRY_VERSION = 2
TELEMETRY_SUFFIXES = (".rl.jsonl.zst", ".rl.jsonl.gz", ".rl.jsonl")
MAX_TELEMETRY_BYTES = 64 * 1024 * 1024

_DUPLICATE_GROUPS = (
    ("action", ("move_dir", "verb", "arg1", "arg2")),
    ("policy", ("reward", "cum_reward", "value", "entropy", "p_win", "p_death_5s", "expected_dmg_5s")),
    ("rays", ("clr8", "light8", "web8")),
    ("vision", ("in_light", "light_val", "vis_radius", "darkness_ticks", "has_nightvision")),
    ("masks", ("move_mask", "verb_mask", "legal_counts")),
)


class _BoundedBinaryReader(io.RawIOBase):
    """Streaming binary wrapper enforcing a strict decompressed byte cap without full-file buffering."""

    def __init__(self, inner, max_bytes: int = MAX_TELEMETRY_BYTES):
        self._inner = inner
        self._max_bytes = int(max_bytes)
        self._total = 0
        self.eof_reached = False

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        chunk = self._inner.read(len(b))
        if not chunk:
            self.eof_reached = True
            return 0
        self._total += len(chunk)
        if self._total > self._max_bytes:
            raise ValueError(f"telemetry exceeds {self._max_bytes} byte decompressed limit")
        n = len(chunk)
        b[:n] = chunk
        return n


def _zstd_backend() -> tuple[str | None, object | str | None]:
    try:
        mod = importlib.import_module("zstandard")
        return "zstandard", mod
    except ImportError:
        pass
    zstd_cli = shutil.which("zstd")
    if zstd_cli:
        return "cli", zstd_cli
    return None, None


def default_telemetry_suffix() -> str:
    """Prefer `.rl.jsonl.zst` when zstd is available, else stdlib `.rl.jsonl.gz`."""
    kind, _ = _zstd_backend()
    return ".rl.jsonl.zst" if kind is not None else ".rl.jsonl.gz"


@contextmanager
def open_telemetry_text(path: str | Path, *, max_bytes: int = MAX_TELEMETRY_BYTES):
    """Stream a `.rl.jsonl.zst`, `.rl.jsonl.gz`, or plain `.rl.jsonl` sidecar under a strict 64 MiB cap."""
    p = Path(path)
    if p.name.endswith(".zst"):
        kind, impl = _zstd_backend()
        if kind == "zstandard":
            with p.open("rb") as raw:
                dctx = impl.ZstdDecompressor()
                with dctx.stream_reader(raw) as reader:
                    bounded = _BoundedBinaryReader(reader, max_bytes=max_bytes)
                    with io.TextIOWrapper(io.BufferedReader(bounded), encoding="utf-8") as txt:
                        yield txt
            return
        if kind == "cli":
            proc = subprocess.Popen(
                [str(impl), "-dc", str(p)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            bounded = _BoundedBinaryReader(proc.stdout, max_bytes=max_bytes)
            err_msg = ""
            normal_exit = False
            try:
                with io.TextIOWrapper(io.BufferedReader(bounded), encoding="utf-8") as txt:
                    yield txt
                normal_exit = True
            finally:
                try:
                    if proc.stdout is not None and not proc.stdout.closed:
                        proc.stdout.close()
                finally:
                    if proc.poll() is None:
                        if not normal_exit or not bounded.eof_reached:
                            proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                    if proc.stderr is not None:
                        try:
                            err_msg = proc.stderr.read().decode("utf-8", errors="replace").strip()
                        finally:
                            proc.stderr.close()
            if normal_exit and bounded.eof_reached and proc.returncode != 0:
                raise RuntimeError(f"zstd decompression failed for {p}: {err_msg}")
            return
        raise RuntimeError(f"cannot read zstd telemetry {p}: neither zstandard nor zstd CLI is installed")
    if p.name.endswith(".gz"):
        with gzip.open(p, "rb") as gz_raw:
            bounded = _BoundedBinaryReader(gz_raw, max_bytes=max_bytes)
            with io.TextIOWrapper(io.BufferedReader(bounded), encoding="utf-8") as txt:
                yield txt
        return
    with p.open("rb") as raw:
        bounded = _BoundedBinaryReader(raw, max_bytes=max_bytes)
        with io.TextIOWrapper(io.BufferedReader(bounded), encoding="utf-8") as txt:
            yield txt


def read_telemetry_lines(path: str | Path, *, max_bytes: int = MAX_TELEMETRY_BYTES) -> list[dict]:
    """Read and parse all non-empty JSON lines from a `.rl.jsonl[.zst|.gz]` sidecar."""
    with open_telemetry_text(path, max_bytes=max_bytes) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _probs(values, mask):
    p = np.asarray(values, dtype=np.float64)
    if p.shape != (9,) or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1.0):
        raise ValueError("expected nine finite normalized probabilities")
    if p[mask == 0].any():
        raise ValueError("policy assigns probability to a masked choice")
    return p.tolist()


def telemetry_step(*, step, obs, ids, masks, action, reward, cum_reward, value,
                   entropy, log_prob, move_probs, verb_probs, tick=None,
                   p_win=None, p_death_5s=None, expected_dmg_5s=None):
    """Convert a single client observation + decision to compact Telemetry v2 wire units."""
    if obs.shape != (OBS,) or ids.shape != (IDS,) or masks.shape != (MASKS,) or not np.isfinite(obs).all():
        raise ValueError("invalid native observation for telemetry")
    move, verb, first, second = map(int, action)
    act = dict(move_dir=move, verb=verb, arg1=first, arg2=second)
    policy = dict(reward=float(reward), cum_reward=float(cum_reward), value=float(value),
                  entropy=float(entropy), log_prob=float(log_prob),
                  move_probs=_probs(move_probs, masks[:9]), verb_probs=_probs(verb_probs, masks[9:18]))
    for key, val in (("p_win", p_win), ("p_death_5s", p_death_5s), ("expected_dmg_5s", expected_dmg_5s)):
        if val is not None:
            fval = float(val)
            if not np.isfinite(fval):
                raise ValueError(f"non-finite {key}")
            policy[key] = fval
    rays = dict(
        clr8=obs[SELF_END - 24:SELF_END - 16].tolist(),
        light8=obs[SELF_END - 16:SELF_END - 8].tolist(),
        web8=obs[SELF_END - 8:SELF_END].tolist(),
    )
    vision = dict(in_light=bool(obs[25]), light_val=float(obs[26]) * 2,
                  vis_radius=float(obs[27]) * 20, darkness_ticks=round(float(obs[28]) * 30),
                  has_nightvision=bool(obs[29]))
    task = dict(mode=int(obs[41:46].argmax()), waypoint_active=bool(obs[46]),
                dx=float(obs[47]) * 32, dz=float(obs[48]) * 32, dist=float(obs[49]) * 32)
    # Sparse indices retain the complete hierarchy without 2,048 mostly-zero bytes.
    slots = {}
    for v, sl in enumerate(ARG_SLICES, 1):
        sub = masks[sl]
        slots[VERB_NAMES[v]] = (np.argwhere(sub.reshape(32, 32)).tolist() if v in (6, 7)
                                else np.flatnonzero(sub).tolist())
    legal = dict(move_mask=masks[:9].tolist(), verb_mask=masks[9:18].tolist(),
                 legal_counts=[int(masks[:9].sum()), *(len(x) for x in slots.values())])
    recipes = [
        dict(slot=i, name=f"{int(ids[96+i]):08x}", name_hash=int(ids[96+i]),
             can_build=bool(r[1]), knows=bool(r[2]), num_ingredients_norm=float(r[3]),
             categories=r[4:].tolist())
        for i, r in enumerate(obs[ENT_END:].reshape(24, 8)) if r[0]
    ]
    entities = [
        dict(slot=i, prefab_hash=int(ids[32+i]), anim_hash=int(ids[64+i]),
             dx=float(e[1]) * 32, dz=float(e[2]) * 32, dist=float(e[3]) * 32,
             cos_rot=float(e[6]), sin_rot=float(e[7]), anim_frame=round(float(e[9]) * 30),
             is_aggroed=bool(e[14]), effect_radius=float(e[27]) * 10,
             is_hazard_or_web=bool(e[29]), is_designated_target=bool(e[32]))
        for i, e in enumerate(obs[INV_END:ENT_END].reshape(32, ENT_FEAT)) if e[0]
    ]
    return dict(type="step", tick=tick, step=step,
                action=act, policy=policy, rays=rays, vision=vision, task=task,
                masks=dict(**legal, arg_slots=slots), recipes=recipes, entities_obs=entities)


def validate_ticks_per_step(ticks_per_step):
    if type(ticks_per_step) is not int or not 1 <= ticks_per_step <= 60:
        raise ValueError("ticks_per_step must be an integer in [1, 60]")


def _compact_v2_record(record: dict, *, first: bool, prev_recipes) -> tuple[dict, object]:
    out = dict(record)
    for section, keys in _DUPLICATE_GROUPS:
        sub = out.get(section)
        if isinstance(sub, dict):
            for key in keys:
                if key in out and key in sub and out[key] == sub[key]:
                    out.pop(key, None)
    recipes = out.get("recipes")
    if isinstance(recipes, list):
        if not first and recipes == prev_recipes:
            out.pop("recipes", None)
        else:
            prev_recipes = recipes
    return out, prev_recipes


def _write_lines_atomic(tmp: Path, lines: list[str], *, mode: str) -> None:
    payload = "".join(lines).encode("utf-8")
    if mode == "zst":
        kind, impl = _zstd_backend()
        if kind == "zstandard":
            cctx = impl.ZstdCompressor(level=3)
            with tmp.open("wb") as f:
                f.write(cctx.compress(payload))
            return
        if kind == "cli":
            with tmp.open("wb") as out_f:
                proc = subprocess.run(
                    [str(impl), "-3", "-q", "-c"],
                    input=payload,
                    stdout=out_f,
                    stderr=subprocess.PIPE,
                    check=False,
                )
            if proc.returncode != 0:
                err = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"zstd compression failed: {err}")
            return
        raise RuntimeError("zstd compression requested but neither zstandard nor zstd CLI is available")
    if mode == "gz":
        with gzip.open(tmp, "wb", compresslevel=6) as f:
            f.write(payload)
        return
    with tmp.open("wb") as f:
        f.write(payload)


def export_episode_telemetry(path, rows, *, scenario=None, seed=None, checkpoint_step=None,
                             rtt_ms=None, obs_delay_ticks=None, ticks_per_step=2, overwrite: bool = False) -> Path:
    """Write one complete, ordered Telemetry v2 episode beside a replay or to an explicit telemetry path."""
    validate_ticks_per_step(ticks_per_step)
    path = Path(path)
    if path.name.endswith(".rl.jsonl.zst"):
        mode = "zst"
    elif path.name.endswith(".rl.jsonl.gz"):
        mode = "gz"
    elif path.name.endswith(".rl.jsonl"):
        mode = "plain"
    else:
        suffix = default_telemetry_suffix()
        if path.suffix == ".dstreplay":
            path = path.with_suffix(suffix)
        else:
            path = Path(f"{path}{suffix}")
        mode = "zst" if suffix.endswith(".zst") else "gz"

    path.parent.mkdir(parents=True, exist_ok=True)
    header = dict(type="header", schema=TELEMETRY_SCHEMA, version=TELEMETRY_VERSION,
                  tick_rate_hz=30, ticks_per_step=ticks_per_step, scenario=scenario, seed=seed,
                  checkpoint_step=checkpoint_step, rtt_ms=rtt_ms, obs_delay_ticks=obs_delay_ticks)

    lines = [json.dumps(header, allow_nan=False) + "\n"]
    prev_step = prev_tick = -1
    prev_recipes = None
    first = True
    for record in rows:
        if record.get("tick") is None:
            record = dict(record, tick=record["step"] * ticks_per_step)
        if record["tick"] <= prev_tick or record["step"] <= prev_step:
            raise ValueError("telemetry ticks and steps must be strictly increasing")
        prev_tick, prev_step = record["tick"], record["step"]
        compact, prev_recipes = _compact_v2_record(record, first=first, prev_recipes=prev_recipes)
        first = False
        lines.append(json.dumps(compact, separators=(",", ":"), allow_nan=False) + "\n")
    if prev_tick < 0:
        raise ValueError("cannot export an empty episode")

    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        _write_lines_atomic(tmp, lines, mode=mode)
        if overwrite:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path
