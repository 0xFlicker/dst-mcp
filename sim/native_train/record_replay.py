"""Record deterministic real-Lua policy episodes for dst-viewer."""

import argparse
from contextlib import contextmanager, suppress
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np
import torch

from . import IDS, MASKS, OBS
from .env import library_path, scenario_shard
from .eval import client_tensors
from .model import load_checkpoint, resolve_device
from .replay_io import TELEMETRY_SCHEMA, TELEMETRY_SUFFIXES, open_telemetry_text

RELEASE = Path(__file__).resolve().parents[1] / "dst-rust-sim" / "target" / "release"


def verify_pair(path, result):
    # The Rust producer decodes every replay frame before publishing the pair.
    if result["steps"] <= 0:
        raise ValueError("recorder must produce at least one step")
    allowed_sidecars = {path.with_suffix(sfx) for sfx in TELEMETRY_SUFFIXES}
    sidecar = Path(result["telemetry"])
    if Path(result["replay"]) != path or sidecar not in allowed_sidecars:
        raise ValueError("recorder returned unexpected output paths")
    with path.open("rb") as stream:
        if stream.read(8) != b"DSTRPL01":
            raise ValueError(f"invalid replay header in {path}")
    with open_telemetry_text(sidecar) as stream:
        header = json.loads(stream.readline())
        if (header["type"] != "header" or header["schema"] != TELEMETRY_SCHEMA
                or header.get("version") not in (1, 2)):
            raise ValueError(f"invalid telemetry header in {sidecar}")
        row = None
        for step in range(result["steps"]):
            row = json.loads(stream.readline())
            if (row["type"], row["step"], row["tick"]) != ("step", step, step * 2):
                raise ValueError(f"invalid telemetry sequence in {sidecar}")
        if stream.read() or row is None or not math.isclose(
                row["policy"]["cum_reward"], result["return"], rel_tol=1e-5, abs_tol=1e-4):
            raise ValueError(f"inconsistent episode in {sidecar}")


@contextmanager
def _recorder(command):
    # A full stderr pipe must never block the child during the interactive exchange.
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
            text=True, encoding="utf-8") as proc:
        try:
            yield proc
        except BaseException as exc:
            with suppress(BrokenPipeError):
                proc.stdin.close()
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            errors.seek(max(0, errors.tell() - 8192))
            detail = errors.read().decode("utf-8", errors="replace").strip()
            if detail and isinstance(exc, Exception):
                raise RuntimeError(f"{exc}\nRecorder stderr: {detail}") from exc
            raise


@torch.inference_mode()
def record(args, model, state, scenario):
    path = args.out_dir / f"{scenario}-{args.seed}.dstreplay"
    # Use the recorder built with the training worker, including isolated builds.
    directory = library_path().parent if "DST_RL_LIB" in os.environ else RELEASE
    command = [directory / "dst-sim-cli", "record-policy", "--scenario", scenario,
               "--seed", str(args.seed), "--max-steps", str(args.max_steps),
               "--scripts-zip", args.scripts_zip, "--replay", path,
               "--rtt-mean-ms", str(args.rtt_mean_ms), "--rtt-jitter-ms", str(args.rtt_jitter_ms),
               "--policy-name", args.checkpoint.stem]
    shard = args.shard
    if shard is None and scenario_shard(scenario) is None:
        shard = state.get("shard")
        if shard not in ("overworld", "caves"):
            raise ValueError(f"{scenario} requires --shard <overworld|caves> when checkpoint shard is ambiguous")
    for key, value in (("--shard", shard), ("--checkpoint-step", state.get("steps")),
                       ("--arena-bank", args.arena_bank),
                       ("--data-dir", args.data_dir)):
        if value is not None:
            command.extend([key, str(value)])
    if getattr(args, "torch_toss_skill", None) is not None:
        command.extend(["--torch-toss-skill", "true" if args.torch_toss_skill else "false"])
    hx = critic_hx = None
    step = 0
    with _recorder(command) as proc:
        for line in proc.stdout:
            msg = json.loads(line)
            if msg["type"] == "done":
                proc.stdin.close()
                if not step or msg["steps"] != step or proc.wait(timeout=10) or proc.stdout.read():
                    raise RuntimeError("invalid recorder completion")
                verify_pair(path, msg)
                return msg
            if (msg["type"], msg["step"], msg["tick"]) != ("obs", step, step * 2):
                raise ValueError("unexpected policy request")
            batch = tuple(np.asarray(msg[key], dtype=dtype).reshape(1, size)
                          for key, dtype, size in (("obs", np.float32, OBS), ("ids", np.uint32, IDS),
                                                   ("masks", np.uint8, MASKS)))
            obs, ids, masks = client_tensors(batch, args.device)
            out = model.actor(obs, ids, masks, hx=hx, deterministic=True)
            hx = out["next_hx"]
            response = dict(zip(("move_dir", "verb", "arg1", "arg2"), out["actions"][0].tolist()))
            response.update({k: out[k][0].tolist() for k in (
                "entropy", "log_prob", "move_probs", "verb_probs",
                "p_win", "p_death_5s", "expected_dmg_5s",
            )})
            response["value"] = None
            if args.critic:
                critic = model.critic(obs, ids, hx=critic_hx)
                critic_hx = critic["next_hx"]
                response["value"] = critic["value"].item()
            print(json.dumps(response, allow_nan=False), file=proc.stdin, flush=True)
            step += 1
        raise RuntimeError("recorder exited without completion")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--shard", choices=("overworld", "caves"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scripts-zip", type=Path, required=True)
    parser.add_argument("--arena-bank", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--seed", type=int, default=1_000_000)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--rtt-mean-ms", type=float, default=55)
    parser.add_argument("--rtt-jitter-ms", type=float, default=25)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--critic", action="store_true", help="plot client-only critic estimates")
    parser.add_argument(
        "--torch-toss-skill",
        choices=("true", "false"),
        default=None,
        help="pin Wilson's wilson_torch_7 skill on/off (default: randomized by seed)",
    )
    args = parser.parse_args(argv)
    if args.torch_toss_skill is not None:
        args.torch_toss_skill = args.torch_toss_skill == "true"
    args.device = resolve_device(args.device)
    scenarios = [name.strip() for name in args.scenarios.split(",")]
    if len(set(scenarios)) != len(scenarios) or not all(s.isidentifier() for s in scenarios):
        parser.error("expected distinct comma-separated scenario names")
    if "ancient_guardian" in scenarios and (len(scenarios) != 1 or not args.arena_bank):
        parser.error("record ancient_guardian alone with --arena-bank from map_model.guardian_arenas")
    model, state = load_checkpoint(args.checkpoint, args.device, load_critic=args.critic)
    model.eval()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{'Scenario':32} {'Steps':>6} {'Return':>10}  Outcome")
    for scenario in scenarios:
        result = record(args, model, state, scenario)
        print(f"{scenario:32} {result['steps']:6} {result['return']:10.3f}  {result['outcome']}")
    print(shlex.join([str(RELEASE / "dst-viewer"), "serve", "--dir", str(args.out_dir)]))


if __name__ == "__main__":
    main()
