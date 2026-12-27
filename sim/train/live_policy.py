"""Loopback-only HTTP live RL policy inference server for real Steam DST trials.

Reuses the exact tested `FrameObsTracker` (196-float `obs.rs` schema + 18-verb legality mask)
from `sim/train/dataset.py` and `ActorNet` from `sim/train/model.py` (supporting both `mlp`
and `gru` checkpoints while strictly enforcing `engine_fingerprint` and `obs_schema_hash` locks).

Endpoints (strictly bound to `127.0.0.1:<port>`, rejecting non-loopback Host / browser Origin):
- `GET  /health` -> server status, loaded checkpoint metadata, step/verb counters
- `POST /reset`  -> clear `FrameObsTracker` and GRU hidden state cleanly
- `POST /act`    -> accept a `demo_rec` arena frame JSON and return `(move, move_dx, move_dz, verb)`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from . import (
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    MOVE_ACTIONS,
    OBS_DIM,
    VERB_ACTIONS,
    VERB_NAMES,
)
from .dataset import (
    GLOWBERRY_DURATION_SECS,
    WORMLIGHT_GREATER_DURATION_SECS,
    V_EAT_GLOWBERRY,
    V_TOSS_TORCH,
    FrameObsTracker,
    _map_rpc_to_verb,
    is_valid_torch_toss_confirm,
)
from .model import ActorCritic, load_checkpoint

MAX_BODY_BYTES = 512 * 1024


def move_dir_to_vec(move_dir: int) -> tuple[float, float]:
    """Convert discrete `move_17` (`0 = STOP`, `1..=16 = compass`) to world-space `(dx, dz)`
    satisfying DST's `RPC.DirectWalking` unit-circle check (`dx^2 + dz^2 < 1.01`)."""
    if move_dir <= 0 or move_dir >= MOVE_ACTIONS:
        return 0.0, 0.0
    ang = (move_dir - 1) * (math.tau / 16.0)
    return round(math.cos(ang), 4), round(math.sin(ang), 4)


class LivePolicyEngine:
    """Thread-safe stateful RL policy runner for live DST arena frames."""

    def __init__(
        self,
        model: ActorCritic,
        *,
        ckpt_path: Optional[Path | str] = None,
        metadata: Optional[dict[str, Any]] = None,
        device: torch.device | str = "cpu",
        deterministic: bool = True,
        seed: int = 42,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.ckpt_path = str(ckpt_path) if ckpt_path is not None else "<in-memory>"
        self.ckpt_resolved = str(Path(ckpt_path).resolve()) if ckpt_path is not None else None
        self.ckpt_sha256: Optional[str] = None
        if ckpt_path is not None and Path(ckpt_path).is_file():
            self.ckpt_sha256 = hashlib.sha256(Path(ckpt_path).read_bytes()).hexdigest()
        self.metadata = dict(metadata or {})
        self.deterministic = bool(deterministic)
        self.rng_seed = int(seed)

        self._lock = threading.Lock()
        self.tracker = FrameObsTracker()
        self.h_actor: Optional[torch.Tensor] = None
        self.episode_id: int = 0
        self.episode_steps: int = 0
        self.total_steps: int = 0
        self.last_session: Optional[str] = None
        self.last_sim_t: Optional[float] = None
        self.last_px: Optional[float] = None
        self.last_pz: Optional[float] = None
        self.last_recorded_torches: list[dict] = []
        self.last_unconfirmed_glow_drop_t: Optional[float] = None
        self.last_unconfirmed_torch_drop: Optional[tuple[float, float, float]] = None
        self.last_move: int = 0
        self.last_verb: int = 0
        self.last_latency_ms: float = 0.0
        self.verb_counts: list[int] = [0] * VERB_ACTIONS

        self._reset_locked(bump_episode=False)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path | str,
        *,
        device: str = "cpu",
        deterministic: bool = True,
        seed: int = 42,
    ) -> "LivePolicyEngine":
        dev = cls._resolve_device(device)
        model, meta = load_checkpoint(ckpt_path, device=dev, load_critic=False)
        return cls(
            model,
            ckpt_path=ckpt_path,
            metadata=meta,
            device=dev,
            deterministic=deterministic,
            seed=seed,
        )

    @staticmethod
    def _resolve_device(device_str: str) -> torch.device:
        s = str(device_str).strip()
        if s == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(s)

    def _reset_locked(self, *, bump_episode: bool) -> None:
        self.tracker.reset()
        self.h_actor = self.model.actor.init_hidden(1, self.device)
        if bump_episode:
            self.episode_id += 1
        self.episode_steps = 0
        self.last_session = None
        self.last_sim_t = None
        self.last_px = None
        self.last_pz = None
        self.last_recorded_torches = []
        self.last_unconfirmed_glow_drop_t = None
        self.last_unconfirmed_torch_drop = None
        self.last_move = 0
        self.last_verb = 0

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._reset_locked(bump_episode=True)
            return {"ok": True, "episode_id": self.episode_id}

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "ckpt": self.ckpt_path,
                "ckpt_resolved": self.ckpt_resolved,
                "ckpt_sha256": self.ckpt_sha256,
                "arch": self.model.arch,
                "hidden_dim": self.model.hidden_dim,
                "device": str(self.device),
                "deterministic": self.deterministic,
                "obs_dim": OBS_DIM,
                "obs_schema_hash": f"0x{EXPECTED_OBS_SCHEMA_HASH:016x}",
                "engine_fingerprint": f"0x{EXPECTED_ENGINE_FINGERPRINT:016x}",
                "episode_id": self.episode_id,
                "episode_steps": self.episode_steps,
                "total_steps": self.total_steps,
                "last_move": self.last_move,
                "last_verb": self.last_verb,
                "last_verb_name": VERB_NAMES[self.last_verb],
                "last_latency_ms": round(self.last_latency_ms, 3),
                "verb_counts": {VERB_NAMES[i]: c for i, c in enumerate(self.verb_counts) if c > 0},
            }

    @torch.no_grad()
    def step(self, frame: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(frame, dict):
            raise ValueError("frame payload must be a JSON object")

        t0 = time.perf_counter()
        with self._lock:
            lc = str(frame.get("lc") or "in_game")
            if lc != "in_game":
                if self.episode_steps > 0 or self.last_session is not None:
                    self._reset_locked(bump_episode=True)
                return {
                    "ok": True,
                    "active": False,
                    "reason": f"lifecycle={lc}",
                    "episode_id": self.episode_id,
                    "step": 0,
                    "move": 0,
                    "move_dx": 0.0,
                    "move_dz": 0.0,
                    "verb": 0,
                    "verb_name": VERB_NAMES[0],
                    "legal_verbs": [0],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }

            sess = frame.get("session")
            sess_s = str(sess) if sess is not None else None
            sim_t_raw = frame.get("sim_t")
            sim_t = float(sim_t_raw) if sim_t_raw is not None else None

            need_reset = False
            if sess_s is not None and self.last_session is not None and sess_s != self.last_session:
                need_reset = True
            elif sim_t is not None and self.last_sim_t is not None:
                if sim_t < self.last_sim_t - 1.0:
                    need_reset = True
                elif sim_t < self.last_sim_t - 1e-4:
                    # Drop minor (<1s) out-of-order pipelined snapshot without resetting tracker or GRU state,
                    # but still preserve its batched RPCs so delayed eat/toss intents confirm properly!
                    stale_rpcs = frame.get("rpcs") or []
                    if stale_rpcs:
                        p_stale = frame.get("p") or {}
                        sx = float(p_stale.get("x", self.last_px or 0.0) or 0.0)
                        sz = float(p_stale.get("z", self.last_pz or 0.0) or 0.0)
                        self.tracker.observe_rpcs(stale_rpcs, sim_t, sx, sz, self.last_recorded_torches)
                        for rpc in stale_rpcs:
                            v_id, _ = _map_rpc_to_verb(rpc, sx, sz)
                            if (
                                v_id == V_EAT_GLOWBERRY
                                and self.last_unconfirmed_glow_drop_t is not None
                                and (sim_t - 0.1) <= self.last_unconfirmed_glow_drop_t <= (sim_t + 1.5)
                            ):
                                elapsed = max(0.0, self.last_sim_t - self.last_unconfirmed_glow_drop_t)
                                item_obj = rpc.get("item") if isinstance(rpc, dict) else None
                                item_pref = item_obj.get("prefab") if isinstance(item_obj, dict) else None
                                dur = (
                                    WORMLIGHT_GREATER_DURATION_SECS
                                    if item_pref == "wormlight"
                                    else GLOWBERRY_DURATION_SECS
                                )
                                rem = max(0.0, dur - elapsed)
                                if rem >= self.tracker.glow_rem:
                                    self.tracker.glow_rem = rem
                                    self.tracker.glow_max_secs = dur
                                self.tracker.pending_glow_eat_until_t = -99.0
                                self.last_unconfirmed_glow_drop_t = None
                            elif (
                                v_id == V_TOSS_TORCH
                                and self.last_unconfirmed_torch_drop is not None
                                and (sim_t - 0.1) <= self.last_unconfirmed_torch_drop[0] <= (sim_t + 1.2)
                            ):
                                drop_t, _, _ = self.last_unconfirmed_torch_drop
                                tx_p = float(rpc.get("x", sx))
                                tz_p = float(rpc.get("z", sz))
                                elapsed = max(0.0, self.last_sim_t - drop_t)
                                self.tracker.ground_torches.append(
                                    {
                                        "x": tx_p,
                                        "z": tz_p,
                                        "rem": max(0.0, 150.0 - elapsed),
                                        "land_t": drop_t + 0.35,
                                        "excluded_ids": frozenset(),
                                    }
                                )
                                self.tracker.pending_toss = None
                                self.last_unconfirmed_torch_drop = None
                    return {
                        "ok": True,
                        "active": False,
                        "stale": True,
                        "reason": "out_of_order_frame",
                        "episode_id": self.episode_id,
                        "step": self.episode_steps,
                        "move": self.last_move,
                        "move_dx": move_dir_to_vec(self.last_move)[0],
                        "move_dz": move_dir_to_vec(self.last_move)[1],
                        "verb": 0,
                        "verb_name": VERB_NAMES[0],
                        "legal_verbs": [0],
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    }
            if need_reset:
                self._reset_locked(bump_episode=True)

            # Register RPCs emitted between the prior tick and this snapshot BEFORE extracting so
            # inventory deltas that already completed on this frame (e.g. glowberry eat / torch toss)
            # confirm immediately instead of being missed!
            t_cur = sim_t if sim_t is not None else 0.0
            p_raw = frame.get("p") or {}
            prior_px = self.last_px if self.last_px is not None else float(p_raw.get("x", 0.0) or 0.0)
            prior_pz = self.last_pz if self.last_pz is not None else float(p_raw.get("z", 0.0) or 0.0)
            self.tracker.observe_rpcs(
                frame.get("rpcs") or [],
                t_cur,
                prior_px,
                prior_pz,
                self.last_recorded_torches,
            )

            prev_glow_before = self.tracker.prev_glow_cnt
            prev_torch_before = self.tracker.prev_torch_cnt
            glow_rem_before = self.tracker.glow_rem
            n_ground_torches_before = len(self.tracker.ground_torches)

            res = self.tracker.extract_frame(frame)
            if not np.all(np.isfinite(res.obs)):
                raise ValueError("Non-finite observation produced from live arena frame")

            cur_glow = int(p_raw.get("glow_cnt", 0) or 0)
            cur_torch = int(p_raw.get("torch_cnt", 0) or 0)
            if prev_glow_before is not None and cur_glow < prev_glow_before and self.tracker.glow_rem <= glow_rem_before:
                self.last_unconfirmed_glow_drop_t = t_cur
            elif self.tracker.glow_rem > glow_rem_before:
                self.last_unconfirmed_glow_drop_t = None
            if (
                prev_torch_before is not None
                and cur_torch < prev_torch_before
                and len(self.tracker.ground_torches) == n_ground_torches_before
                and is_valid_torch_toss_confirm(bool(p_raw.get("busy", False)), str(p_raw.get("anim") or ""))
            ):
                self.last_unconfirmed_torch_drop = (t_cur, res.px, res.pz)
            elif len(self.tracker.ground_torches) > n_ground_torches_before:
                self.last_unconfirmed_torch_drop = None

            self.last_px = res.px
            self.last_pz = res.pz
            self.last_recorded_torches = res.recorded_torches

            obs_t = torch.from_numpy(res.obs).unsqueeze(0).to(self.device)
            mm_t = torch.from_numpy(res.move_mask).unsqueeze(0).to(self.device)
            vm_t = torch.from_numpy(res.verb_mask).unsqueeze(0).to(self.device)

            m_act, v_act, next_h, _ = self.model.act_inference(
                obs_t,
                mm_t,
                vm_t,
                self.h_actor,
                deterministic=self.deterministic,
            )
            self.h_actor = next_h

            move = int(m_act.item())
            verb = int(v_act.item())
            move_dx, move_dz = move_dir_to_vec(move)

            self.last_session = sess_s
            self.last_sim_t = sim_t
            self.episode_steps += 1
            self.total_steps += 1
            self.last_move = move
            self.last_verb = verb
            self.verb_counts[verb] += 1
            lat_ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = lat_ms

            legal_verbs = [int(i) for i in range(VERB_ACTIONS) if res.verb_mask[i] != 0]
            return {
                "ok": True,
                "active": True,
                "episode_id": self.episode_id,
                "step": self.episode_steps,
                "move": move,
                "move_dx": move_dx,
                "move_dz": move_dz,
                "verb": verb,
                "verb_name": VERB_NAMES[verb],
                "legal_verbs": legal_verbs,
                "latency_ms": round(lat_ms, 3),
            }


def create_policy_http_server(
    engine: LivePolicyEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8767,
) -> ThreadingHTTPServer:
    if host != "127.0.0.1":
        raise ValueError(f"Live policy server must bind strictly to 127.0.0.1, got {host!r}")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _allowed_host(self) -> bool:
            if self.headers.get("Origin"):
                return False
            actual_port = self.server.server_address[1]
            hdr = (self.headers.get("Host") or "").strip().lower()
            return hdr in (f"127.0.0.1:{actual_port}", f"localhost:{actual_port}")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if not self._allowed_host():
                self._send_json(403, {"error": "Only local, non-browser clients are allowed."})
                return
            if self.path == "/health":
                self._send_json(200, engine.health())
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if not self._allowed_host():
                self._send_json(403, {"error": "Only local, non-browser clients are allowed."})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length"})
                return
            if length < 0 or length > MAX_BODY_BYTES:
                self._send_json(413, {"error": f"Payload exceeds {MAX_BODY_BYTES} bytes"})
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            if self.path == "/reset":
                self._send_json(200, engine.reset())
                return
            if self.path == "/act":
                try:
                    resp = engine.step(body)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, resp)
                return
            self._send_json(404, {"error": "Not found"})

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Loopback live RL policy server for DST MCP")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to trained ActorNet checkpoint (.pt)")
    parser.add_argument("--port", type=int, default=8767, help="Loopback TCP port (default 8767)")
    parser.add_argument("--device", type=str, default="cpu", help="Inference device: cpu, cuda, mps, auto (default cpu)")
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample from masked policy distribution instead of greedy argmax",
    )
    args = parser.parse_args()

    engine = LivePolicyEngine.from_checkpoint(
        args.ckpt,
        device=args.device,
        deterministic=not args.stochastic,
    )
    server = create_policy_http_server(engine, host="127.0.0.1", port=args.port)
    info = engine.health()
    print(
        f"[live_policy] Ready at http://127.0.0.1:{args.port}/act | "
        f"ckpt={args.ckpt} arch={info['arch']} hidden={info['hidden_dim']} "
        f"device={info['device']} det={info['deterministic']}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("[live_policy] Stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
