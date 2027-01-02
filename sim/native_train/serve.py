"""Loopback-only HTTP inference server for stock `dst_native_v1.2` checkpoints.

Encodes strictly client-visible JSON snapshots through `libdst_rl`'s C-ABI
`dst_encode_client_snapshot_json` (reusing 100% of Rust `ZeroCheatView` sorting,
4+4 `charge_barrier` overflow rescue, and Build 768999 legal mask validation),
steps the recurrent `DstNativeV1ActorCritic`, and returns exact GUID-addressed
dispatch actions plus compact Telemetry v2 summaries compatible with
`dst-viewer convert` and `replay_io.py`.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import asdict, dataclass, field
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Mapping

import numpy as np
import torch

from . import IDS, MASKS, MOVE_VERBS, MOVES, OBS, SCHEMA_VERSION, VERB_NAMES, VERBS
from .env import check_abi, library_path
from .model import load_checkpoint, resolve_device
from .replay_io import (
    default_telemetry_suffix,
    export_episode_telemetry,
    telemetry_step,
    validate_ticks_per_step,
)

TELEMETRY_COMPRESSIONS = ("auto", "zstd", "gzip", "none")

MAX_PAYLOAD_BYTES = 2 * 1024 * 1024
MAX_SESSIONS = 64
MAX_TELEMETRY_STEPS_PER_SESSION = 18_000
MAX_CONCURRENT_REQUESTS = 8
DEFAULT_REQUEST_TIMEOUT_S = 5.0
META_BUF_BYTES = 256 * 1024
ERR_BUF_BYTES = 1024


class SequenceConflictError(ValueError):
    """Raised when an incoming /act step is duplicate or out-of-order for a session."""
_DIAG = math.sqrt(0.5)
MOVE_VECS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),      # 0 STOP
    (1.0, 0.0),      # 1 E
    (_DIAG, _DIAG),  # 2 NE
    (0.0, 1.0),      # 3 N
    (-_DIAG, _DIAG), # 4 NW
    (-1.0, 0.0),     # 5 W
    (-_DIAG, -_DIAG),# 6 SW
    (0.0, -1.0),     # 7 S
    (_DIAG, -_DIAG), # 8 SE
)
_SNAPSHOT_KEYS = frozenset({"tick", "task", "player", "world", "inv", "entities", "recipes"})
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class ClientSnapshotEncoder:
    """Thin ctypes wrapper around `libdst_rl::dst_encode_client_snapshot_json`."""

    def __init__(self, lib_path: str | Path | None = None):
        self.lib_path = library_path(lib_path)
        self._lib = ct.CDLL(str(self.lib_path))
        self.obs_spec = check_abi(self._lib)
        fn = getattr(self._lib, "dst_encode_client_snapshot_json", None)
        if fn is None:
            raise RuntimeError(
                f"{self.lib_path} does not export dst_encode_client_snapshot_json; "
                "rebuild with `cargo build --release --offline -p dst-rl`"
            )
        fn.argtypes = [
            ct.POINTER(ct.c_uint8), ct.c_size_t,
            ct.POINTER(ct.c_float),
            ct.POINTER(ct.c_uint32),
            ct.POINTER(ct.c_uint8),
            ct.POINTER(ct.c_uint8), ct.c_size_t, ct.POINTER(ct.c_size_t),
            ct.POINTER(ct.c_uint8), ct.c_size_t,
        ]
        fn.restype = ct.c_int32
        self._encode_fn = fn

    def encode(
        self,
        snapshot: Mapping[str, Any] | bytes | str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        if isinstance(snapshot, bytes):
            raw = snapshot
        elif isinstance(snapshot, str):
            raw = snapshot.encode("utf-8")
        elif isinstance(snapshot, Mapping):
            raw = json.dumps(snapshot, separators=(",", ":"), allow_nan=False).encode("utf-8")
        else:
            raise ValueError("snapshot must be a JSON object, str, or bytes")
        if not raw or len(raw) > MAX_PAYLOAD_BYTES:
            raise ValueError(f"snapshot JSON size {len(raw)} outside 1..={MAX_PAYLOAD_BYTES}")

        obs = np.empty(OBS, dtype=np.float32)
        ids = np.empty(IDS, dtype=np.uint32)
        masks = np.empty(MASKS, dtype=np.uint8)
        json_buf = np.frombuffer(raw, dtype=np.uint8)
        meta_buf = np.empty(META_BUF_BYTES, dtype=np.uint8)
        meta_len = ct.c_size_t(0)
        err_buf = (ct.c_uint8 * ERR_BUF_BYTES)()

        rc = self._encode_fn(
            json_buf.ctypes.data_as(ct.POINTER(ct.c_uint8)),
            len(raw),
            obs.ctypes.data_as(ct.POINTER(ct.c_float)),
            ids.ctypes.data_as(ct.POINTER(ct.c_uint32)),
            masks.ctypes.data_as(ct.POINTER(ct.c_uint8)),
            meta_buf.ctypes.data_as(ct.POINTER(ct.c_uint8)),
            META_BUF_BYTES,
            ct.byref(meta_len),
            err_buf,
            ERR_BUF_BYTES,
        )
        if rc != 0:
            err_bytes = bytes(err_buf).split(b"\x00", 1)[0]
            msg = err_bytes.decode("utf-8", errors="replace") or "dst_encode_client_snapshot_json failed"
            raise ValueError(msg)

        meta_bytes = meta_buf[: meta_len.value].tobytes()
        dispatch_meta = json.loads(meta_bytes.decode("utf-8")) if meta_bytes else {}
        return obs, ids, masks, dispatch_meta


@dataclass
class _SpecialistBundle:
    name: str
    checkpoint_path: Path
    checkpoint_sha256: str
    model: Any
    training_state: dict[str, Any]


@dataclass
class _SessionState:
    actor_hx: torch.Tensor
    critic_hx: torch.Tensor | None
    specialist_hx: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = field(default_factory=dict)
    active_specialist: str = "default"
    last_ag_seen_at: float = 0.0
    step: int = 0
    last_req_step: int | None = None
    last_tick: int = -1
    flush_seq: int = 0
    telemetry_disabled: bool = False
    created_at: float = field(default_factory=time.time)
    last_used_at: float = field(default_factory=time.time)
    telemetry_rows: list[dict[str, Any]] = field(default_factory=list)


def _decode_dispatch(
    action: tuple[int, int, int, int],
    dispatch_meta: Mapping[str, Any],
) -> dict[str, Any]:
    move_dir, verb, arg1, arg2 = action
    move_active = verb in MOVE_VERBS
    move_dx, move_dz = MOVE_VECS[move_dir] if (move_active and 0 <= move_dir < MOVES) else (0.0, 0.0)
    verb_name = VERB_NAMES[verb] if 0 <= verb < VERBS else "NONE"

    entities = {int(e["slot"]): e for e in dispatch_meta.get("entities", ())}
    inv = {int(it["slot"]): it for it in dispatch_meta.get("inv", ())}
    recipes = {int(r["slot"]): r for r in dispatch_meta.get("recipes", ())}
    apply_inv = dispatch_meta.get("inv_apply_inv_actions", {})
    apply_world = dispatch_meta.get("inv_apply_world_actions", {})

    action_code: str | None = None
    target_guid: int | None = None
    target_x: float | None = None
    target_z: float | None = None
    src_guid: int | None = None
    dst_guid: int | None = None
    inv_slot: int | None = None
    dst_inv_slot: int | None = None
    recipe: str | None = None
    toss_target: list[float] | None = None

    if verb == 1:  # WORLD_PRIMARY
        ent = entities.get(arg1)
        if ent is not None:
            action_code = ent.get("primary_action")
            target_guid = int(ent["guid"])
            target_x = float(ent["x"])
            target_z = float(ent["z"])
    elif verb == 2:  # WORLD_SECONDARY
        ent = entities.get(arg1)
        if ent is not None:
            action_code = ent.get("secondary_action")
            target_guid = int(ent["guid"])
            target_x = float(ent["x"])
            target_z = float(ent["z"])
    elif verb == 3:  # INV_EQUIP
        it = inv.get(arg1)
        if it is not None:
            inv_slot = arg1
            src_guid = int(it["guid"])
            action_code = it.get("equip_action")
    elif verb == 4:  # INV_USE
        it = inv.get(arg1)
        if it is not None:
            inv_slot = arg1
            src_guid = int(it["guid"])
            action_code = it.get("use_action")
            if action_code in ("TOSS", "CASTSPELL") and it.get("toss_target") is not None:
                toss_target = [float(it["toss_target"][0]), float(it["toss_target"][1])]
    elif verb == 5:  # INV_DROP
        it = inv.get(arg1)
        if it is not None:
            inv_slot = arg1
            src_guid = int(it["guid"])
            action_code = "DROP"
    elif verb == 6:  # INV_APPLY_INV
        src_it = inv.get(arg1)
        dst_it = inv.get(arg2)
        if src_it is not None and dst_it is not None:
            inv_slot = arg1
            dst_inv_slot = arg2
            src_guid = int(src_it["guid"])
            dst_guid = int(dst_it["guid"])
            action_code = apply_inv.get(f"{arg1},{arg2}")
    elif verb == 7:  # INV_APPLY_WORLD
        src_it = inv.get(arg1)
        ent = entities.get(arg2)
        if src_it is not None and ent is not None:
            inv_slot = arg1
            src_guid = int(src_it["guid"])
            target_guid = int(ent["guid"])
            target_x = float(ent["x"])
            target_z = float(ent["z"])
            action_code = apply_world.get(f"{arg1},{arg2}")
    elif verb == 8:  # CRAFT
        rec = recipes.get(arg1)
        if rec is not None:
            recipe = str(rec["name"])
            action_code = "BUILD"

    return {
        "move_active": move_active,
        "move_dir": move_dir if move_active else 0,
        "move_dx": round(move_dx, 6),
        "move_dz": round(move_dz, 6),
        "verb": verb,
        "verb_name": verb_name,
        "action_code": action_code,
        "target_guid": target_guid,
        "target_x": target_x,
        "target_z": target_z,
        "src_guid": src_guid,
        "dst_guid": dst_guid,
        "inv_slot": inv_slot,
        "dst_inv_slot": dst_inv_slot,
        "recipe": recipe,
        "toss_target": toss_target,
    }


def _top_probs(probs: list[float], labels: tuple[str, ...], k: int = 3) -> list[dict[str, Any]]:
    ranked = sorted(enumerate(probs), key=lambda kv: kv[1], reverse=True)
    return [
        {"idx": int(i), "name": labels[i], "prob": round(float(p), 4)}
        for i, p in ranked[:k]
        if p > 1e-4
    ]


_MOVE_NAMES = ("STOP", "E", "NE", "N", "NW", "W", "SW", "S", "SE")


class NativePolicyService:
    """Thread-safe recurrent policy inference engine backed by `libdst_rl` + PyTorch."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        specialists: Mapping[str, str | Path] | None = None,
        shard: str = "auto",
        device: str = "auto",
        deterministic: bool = True,
        lib_path: str | Path | None = None,
        telemetry_dir: str | Path | None = None,
        telemetry_compression: str = "auto",
        ticks_per_step: int = 3,
    ):
        if shard not in ("auto", "overworld", "caves"):
            raise ValueError(f"shard must be 'auto', 'overworld', or 'caves', got {shard!r}")
        if telemetry_compression not in TELEMETRY_COMPRESSIONS:
            raise ValueError(
                f"telemetry_compression must be one of {TELEMETRY_COMPRESSIONS}, got {telemetry_compression!r}"
            )
        validate_ticks_per_step(ticks_per_step)
        spec_paths: dict[str, Path] = {}
        if specialists:
            for name, raw_p in specialists.items():
                if name not in ("overworld", "caves", "ag"):
                    raise ValueError(f"unknown specialist name {name!r}; expected overworld, caves, or ag")
                p = Path(raw_p).expanduser().resolve()
                if not p.is_file():
                    raise FileNotFoundError(f"{name} checkpoint not found: {p}")
                spec_paths[name] = p
        if checkpoint_path is not None:
            primary_path = Path(checkpoint_path).expanduser().resolve()
            if not primary_path.is_file():
                raise FileNotFoundError(f"checkpoint not found: {primary_path}")
            primary_name = shard if shard in ("overworld", "caves") else "default"
            spec_paths.setdefault(primary_name, primary_path)
        elif spec_paths:
            primary_name = (
                "overworld" if "overworld" in spec_paths
                else ("caves" if "caves" in spec_paths else next(iter(spec_paths)))
            )
            primary_path = spec_paths[primary_name]
        else:
            raise ValueError("NativePolicyService requires checkpoint_path or at least one specialist checkpoint")

        self.encoder = ClientSnapshotEncoder(lib_path=lib_path)
        self.device = resolve_device(device)
        self.specialists: dict[str, _SpecialistBundle] = {}
        for name, path in spec_paths.items():
            # Single atomic read: hash and deserialize the exact same bytes in memory.
            raw_bytes = path.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            mdl, tstate = load_checkpoint(io.BytesIO(raw_bytes), device=self.device, load_critic=True)
            mdl.eval()
            self.specialists[name] = _SpecialistBundle(
                name=name,
                checkpoint_path=path,
                checkpoint_sha256=sha,
                model=mdl,
                training_state=tstate,
            )
        self.primary_specialist = primary_name
        primary = self.specialists[primary_name]
        self.checkpoint_path = primary.checkpoint_path
        self.checkpoint_sha256 = primary.checkpoint_sha256
        self.model = primary.model
        self.training_state = primary.training_state
        self.shard = shard
        self.deterministic = bool(deterministic)
        self.ticks_per_step = int(ticks_per_step)
        self.telemetry_compression = telemetry_compression
        self.telemetry_suffix = self._resolve_telemetry_suffix(telemetry_compression)
        self.telemetry_dir = Path(telemetry_dir).expanduser().resolve() if telemetry_dir else None
        if self.telemetry_dir is not None:
            self.telemetry_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._sessions: OrderedDict[tuple[str, str], _SessionState] = OrderedDict()
        self._closed = False
        self._infer_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="dst-policy-infer",
        )
        self.warmup_thread_id: int | None = None
        self.last_infer_thread_id: int | None = None
        try:
            self.warmup_ms = self._infer_executor.submit(self._warmup_on_worker).result()
        except Exception:
            self.close()
            raise

    @staticmethod
    def _resolve_telemetry_suffix(compression: str) -> str:
        if compression == "auto":
            return default_telemetry_suffix()
        if compression == "zstd":
            return ".rl.jsonl.zst"
        if compression == "gzip":
            return ".rl.jsonl.gz"
        if compression == "none":
            return ".rl.jsonl"
        raise ValueError(f"unsupported telemetry_compression: {compression!r}")

    def close(self) -> None:
        """Shut down the persistent inference worker thread cleanly."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._infer_executor.shutdown(wait=True, cancel_futures=False)

    def _warmup_on_worker(self) -> float:
        """Run a 1-step synthetic forward pass on the persistent inference worker thread so
        cold worker-local CUDA TLS / cuBLAS context init never stalls req_seq == 0 on a live
        client. Touches zero sessions and writes zero telemetry."""
        t0 = time.perf_counter()
        self.warmup_thread_id = threading.get_ident()
        dummy_snap = {
            "tick": 0,
            "task": {"mode": 3},
            "player": {"x": 0.0, "z": 0.0, "alive": True},
            "world": {"is_day": True},
            "inv": [],
            "entities": [],
            "recipes": [],
        }
        obs, ids, masks, _ = self.encoder.encode(dummy_snap)
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(self.device)
        ids_t = torch.from_numpy(ids.astype(np.int64)).unsqueeze(0).to(self.device)
        masks_t = torch.from_numpy(masks).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            for bundle in self.specialists.values():
                g = bundle.model.config.gru_dim
                actor_hx = torch.zeros((1, g), dtype=torch.float32, device=self.device)
                critic_hx = (
                    torch.zeros((1, g), dtype=torch.float32, device=self.device)
                    if bundle.model.critic is not None
                    else None
                )
                bundle.model.actor.act_and_evaluate(
                    obs_t,
                    ids_t,
                    masks_t,
                    hx=actor_hx,
                    deterministic=self.deterministic,
                    validate_inputs=True,
                )
                if bundle.model.critic is not None:
                    bundle.model.critic(obs_t, ids_t, priv_obs=None, hx=critic_hx)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return round((time.perf_counter() - t0) * 1000.0, 3)

    def _select_specialist(
        self,
        snapshot: Mapping[str, Any],
        state: _SessionState,
        explicit: str | None = None,
    ) -> str:
        if explicit is not None:
            norm = explicit.strip().lower()
            if norm and norm != "auto":
                if norm not in self.specialists:
                    raise ValueError(f"requested specialist {explicit!r} is not loaded (loaded: {sorted(self.specialists)})")
                return norm
        if len(self.specialists) == 1:
            return self.primary_specialist
        world = snapshot.get("world")
        is_caves = bool(isinstance(world, Mapping) and world.get("is_caves"))
        now_s = time.monotonic()
        if is_caves:
            ents = snapshot.get("entities") or ()
            sees_ag = any(
                isinstance(e, Mapping)
                and e.get("prefab") == "minotaur"
                and not e.get("is_dead_or_corpse")
                for e in ents
            )
            if sees_ag:
                state.last_ag_seen_at = now_s
            if "ag" in self.specialists and (sees_ag or (state.last_ag_seen_at > 0.0 and (now_s - state.last_ag_seen_at) <= 10.0)):
                return "ag"
            if "caves" in self.specialists:
                return "caves"
        else:
            state.last_ag_seen_at = 0.0
            if "overworld" in self.specialists:
                return "overworld"
        return self.primary_specialist

    def _infer_step_on_worker(
        self,
        model: Any,
        obs: np.ndarray,
        ids: np.ndarray,
        masks: np.ndarray,
        actor_hx: torch.Tensor,
        critic_hx: torch.Tensor | None,
        deterministic: bool,
    ) -> dict[str, Any]:
        """Run one forward step on the same persistent worker thread warmed up in __init__."""
        self.last_infer_thread_id = threading.get_ident()
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(self.device)
        ids_t = torch.from_numpy(ids.astype(np.int64)).unsqueeze(0).to(self.device)
        masks_t = torch.from_numpy(masks).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            actor_out = model.actor.act_and_evaluate(
                obs_t,
                ids_t,
                masks_t,
                hx=actor_hx,
                deterministic=deterministic,
                validate_inputs=True,
            )
            next_actor_hx = actor_out["next_hx"]
            if model.critic is not None:
                critic_out = model.critic(obs_t, ids_t, priv_obs=None, hx=critic_hx)
                next_critic_hx = critic_out["next_hx"]
                value = float(critic_out["value"][0].item())
            else:
                next_critic_hx = None
                value = 0.0
            return {
                "next_actor_hx": next_actor_hx,
                "next_critic_hx": next_critic_hx,
                "value": value,
                "act_vec": tuple(int(v) for v in actor_out["actions"][0].tolist()),
                "log_prob": float(actor_out["log_prob"][0].item()),
                "entropy": float(actor_out["entropy"][0].item()),
                "move_probs": [float(x) for x in actor_out["move_probs"][0].tolist()],
                "verb_probs": [float(x) for x in actor_out["verb_probs"][0].tolist()],
                "p_win": float(actor_out["p_win"][0].item()),
                "p_death_5s": float(actor_out["p_death_5s"][0].item()),
                "expected_dmg_5s": float(actor_out["expected_dmg_5s"][0].item()),
            }

    def _new_hx(self, bundle: _SpecialistBundle) -> tuple[torch.Tensor, torch.Tensor | None]:
        g = bundle.model.config.gru_dim
        actor_hx = torch.zeros((1, g), dtype=torch.float32, device=self.device)
        critic_hx = (
            torch.zeros((1, g), dtype=torch.float32, device=self.device)
            if bundle.model.critic is not None
            else None
        )
        return actor_hx, critic_hx

    def _new_session(self) -> _SessionState:
        spec_hx = {name: self._new_hx(bundle) for name, bundle in self.specialists.items()}
        actor_hx, critic_hx = spec_hx[self.primary_specialist]
        return _SessionState(
            actor_hx=actor_hx,
            critic_hx=critic_hx,
            specialist_hx=spec_hx,
            active_specialist=self.primary_specialist,
        )

    def _insert_session_locked(self, key: tuple[str, str], state: _SessionState) -> None:
        self._sessions[key] = state
        self._sessions.move_to_end(key)
        while len(self._sessions) > MAX_SESSIONS:
            ev_k, ev_st = self._sessions.popitem(last=False)
            self._flush_session_locked(ev_k, ev_st)

    def _flush_session_locked(
        self,
        key: tuple[str, str],
        state: _SessionState,
        explicit_path: str | Path | None = None,
    ) -> str | None:
        if not state.telemetry_rows:
            return None
        dest: Path | None = None
        if explicit_path is not None:
            dest = Path(explicit_path).expanduser().resolve()
        elif self.telemetry_dir is not None:
            safe = _SAFE_NAME_RE.sub("_", f"{key[0]}_{key[1]}").strip("_") or "session"
            seg = f"_part{state.flush_seq}" if state.flush_seq > 0 else ""
            dest = self.telemetry_dir / f"{safe}_{int(state.created_at)}{seg}{self.telemetry_suffix}"
        if dest is None:
            state.telemetry_rows.clear()
            return None
        written = export_episode_telemetry(
            dest,
            state.telemetry_rows,
            scenario=f"live_{self.shard}",
            seed=0,
            checkpoint_step=self.training_state.get("step") or self.training_state.get("env_steps"),
            ticks_per_step=self.ticks_per_step,
            overwrite=True,
        )
        state.flush_seq += 1
        state.telemetry_rows.clear()
        return str(written)

    def health(self) -> dict[str, Any]:
        with self._lock:
            active_sessions = len(self._sessions)
        return {
            "ok": True,
            "schema_version": SCHEMA_VERSION,
            "checkpoint": str(self.checkpoint_path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_step": self.training_state.get("step") or self.training_state.get("env_steps"),
            "shard": self.shard,
            "device": str(self.device),
            "deterministic": self.deterministic,
            "model_config": asdict(self.model.config),
            "obs_dim": OBS,
            "id_dim": IDS,
            "mask_dim": MASKS,
            "ticks_per_step": self.ticks_per_step,
            "active_sessions": active_sessions,
            "libdst_rl_loaded": True,
            "libdst_rl_path": str(self.encoder.lib_path),
            "telemetry_dir": str(self.telemetry_dir) if self.telemetry_dir else None,
            "telemetry_compression": self.telemetry_compression,
            "telemetry_suffix": self.telemetry_suffix,
            "warmup_ms": self.warmup_ms,
            "specialists": {
                name: {
                    "checkpoint": str(b.checkpoint_path),
                    "checkpoint_sha256": b.checkpoint_sha256,
                    "model_config": asdict(b.model.config),
                }
                for name, b in self.specialists.items()
            },
        }

    def reset(self, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body = body or {}
        if not isinstance(body, Mapping):
            raise ValueError("reset body must be a JSON object")
        session = body.get("session")
        activation_id = body.get("activation_id")
        det = body.get("deterministic")
        if det is not None and not isinstance(det, bool):
            raise ValueError("deterministic must be a boolean")
        flush_path = body.get("telemetry_path")
        if flush_path is not None and (not isinstance(flush_path, str) or not flush_path.strip()):
            raise ValueError("telemetry_path must be a non-empty string")
        if flush_path is not None and self.telemetry_dir is None:
            raise ValueError("telemetry_path requires --telemetry-dir to be configured on serve.py")
        resolved_flush: Path | None = None
        if flush_path is not None:
            assert self.telemetry_dir is not None
            cand = (self.telemetry_dir / Path(flush_path).name).resolve()
            if cand.parent != self.telemetry_dir:
                raise ValueError("telemetry_path must stay inside telemetry_dir")
            resolved_flush = cand

        flushed: list[str] = []
        with self._lock:
            if det is not None:
                self.deterministic = det
            if session is None and activation_id is None:
                for k, st in list(self._sessions.items()):
                    p = self._flush_session_locked(k, st)
                    if p:
                        flushed.append(p)
                self._sessions.clear()
                reset_count = -1
            else:
                key = (str(session or "default"), str(activation_id or "default"))
                old = self._sessions.pop(key, None)
                if old is not None:
                    p = self._flush_session_locked(key, old, explicit_path=resolved_flush)
                    if p:
                        flushed.append(p)
                self._insert_session_locked(key, self._new_session())
                reset_count = 1
            active = len(self._sessions)
        return {
            "ok": True,
            "reset": "all" if reset_count == -1 else "session",
            "deterministic": self.deterministic,
            "active_sessions": active,
            "flushed_telemetry": flushed,
        }

    def flush_all(self) -> list[str]:
        flushed: list[str] = []
        with self._lock:
            for k, st in list(self._sessions.items()):
                p = self._flush_session_locked(k, st)
                if p:
                    flushed.append(p)
        return flushed

    def act(self, body: Mapping[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not isinstance(body, Mapping):
            raise ValueError("request body must be a JSON object")
        if "player" not in body or not isinstance(body["player"], Mapping):
            raise ValueError("request body requires a 'player' object")

        session = str(body.get("session") or "default")
        activation_id = str(body.get("activation_id") or "default")
        reset_hidden = bool(body.get("reset_hidden", False))
        det_override = body.get("deterministic")
        if det_override is not None and not isinstance(det_override, bool):
            raise ValueError("deterministic must be a boolean")
        req_step = body.get("step")
        if req_step is not None and (isinstance(req_step, bool) or not isinstance(req_step, int) or req_step < 0):
            raise ValueError("step must be a non-negative integer")
        req_tick = body.get("tick")
        if req_tick is not None and (isinstance(req_tick, bool) or not isinstance(req_tick, int) or req_tick < 0):
            raise ValueError("tick must be a non-negative integer")

        snapshot = {k: v for k, v in body.items() if k in _SNAPSHOT_KEYS}
        obs, ids, masks, dispatch_meta = self.encoder.encode(snapshot)

        key = (session, activation_id)
        with self._lock:
            if self._closed:
                raise RuntimeError("NativePolicyService is closed")
            det = self.deterministic if det_override is None else det_override
            state = self._sessions.get(key)
            if reset_hidden:
                if req_step is not None and req_step != 0:
                    raise SequenceConflictError(
                        f"reset_hidden=true requires step=0, got step={req_step}"
                    )
                if state is not None and state.last_req_step is not None:
                    raise SequenceConflictError(
                        f"duplicate reset_hidden=true on active session {key} (last_req_step={state.last_req_step}); call POST /reset explicitly"
                    )
                if state is None:
                    state = self._new_session()
                    self._insert_session_locked(key, state)
                else:
                    self._sessions.move_to_end(key)
            else:
                if state is None:
                    state = self._new_session()
                    self._insert_session_locked(key, state)
                else:
                    if req_step is not None and state.last_req_step is not None and req_step <= state.last_req_step:
                        raise SequenceConflictError(
                            f"duplicate or out-of-order step {req_step} <= {state.last_req_step} for {key}"
                        )
                    self._sessions.move_to_end(key)

            explicit_spec = body.get("specialist")
            if explicit_spec is not None and not isinstance(explicit_spec, str):
                raise ValueError("specialist must be a string")
            spec_name = self._select_specialist(snapshot, state, explicit=explicit_spec)
            bundle = self.specialists[spec_name]
            spec_actor_hx, spec_critic_hx = state.specialist_hx.get(spec_name) or self._new_hx(bundle)
            infer_out = self._infer_executor.submit(
                self._infer_step_on_worker,
                bundle.model,
                obs,
                ids,
                masks,
                spec_actor_hx,
                spec_critic_hx,
                det,
            ).result()

            state.specialist_hx[spec_name] = (infer_out["next_actor_hx"], infer_out["next_critic_hx"])
            state.active_specialist = spec_name
            state.actor_hx = infer_out["next_actor_hx"]
            state.critic_hx = infer_out["next_critic_hx"]
            value = infer_out["value"]
            if req_step is not None:
                state.last_req_step = req_step

            act_vec = infer_out["act_vec"]
            log_prob = infer_out["log_prob"]
            entropy = infer_out["entropy"]
            move_probs = infer_out["move_probs"]
            verb_probs = infer_out["verb_probs"]
            p_win = infer_out["p_win"]
            p_death_5s = infer_out["p_death_5s"]
            expected_dmg_5s = infer_out["expected_dmg_5s"]

            step_idx = state.step
            state.step += 1
            tick_val = req_tick if req_tick is not None else step_idx * self.ticks_per_step
            if tick_val <= state.last_tick:
                tick_val = state.last_tick + 1
            state.last_tick = tick_val
            state.last_used_at = time.time()

            tel = telemetry_step(
                step=step_idx,
                tick=tick_val,
                obs=obs,
                ids=ids,
                masks=masks,
                action=act_vec,
                reward=0.0,
                cum_reward=0.0,
                value=value,
                entropy=entropy,
                log_prob=log_prob,
                move_probs=move_probs,
                verb_probs=verb_probs,
                p_win=p_win,
                p_death_5s=p_death_5s,
                expected_dmg_5s=expected_dmg_5s,
            )
            if self.telemetry_dir is not None and not state.telemetry_disabled:
                if len(state.telemetry_rows) >= MAX_TELEMETRY_STEPS_PER_SESSION:
                    try:
                        self._flush_session_locked(key, state)
                    except Exception:  # noqa: BLE001
                        state.telemetry_rows.clear()
                        state.telemetry_disabled = True
                if not state.telemetry_disabled:
                    state.telemetry_rows.append(tel)

        dispatch = _decode_dispatch(act_vec, dispatch_meta)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        rl_policy = {
            "move_dir": dispatch["move_dir"],
            "verb": act_vec[1],
            "verb_name": dispatch["verb_name"],
            "arg1": act_vec[2],
            "arg2": act_vec[3],
            "action_code": dispatch["action_code"],
            "value": round(value, 4),
            "entropy": round(entropy, 4),
            "log_prob": round(log_prob, 4),
            "p_win": round(p_win, 4),
            "p_death_5s": round(p_death_5s, 4),
            "expected_dmg_5s": round(expected_dmg_5s, 3),
            "top_probs": {
                "verb": _top_probs(verb_probs, VERB_NAMES, 3),
                "move": _top_probs(move_probs, _MOVE_NAMES, 3),
            },
            "target_guid": dispatch["target_guid"],
            "inv_slot": dispatch["inv_slot"],
            "recipe": dispatch["recipe"],
            "specialist": spec_name,
            "checkpoint_sha256": bundle.checkpoint_sha256[:12],
            "latency_ms": latency_ms,
        }

        return {
            "ok": True,
            "schema_version": SCHEMA_VERSION,
            "specialist": spec_name,
            "step": step_idx,
            "tick": tick_val,
            "action": {
                "move_dir": act_vec[0],
                "verb": act_vec[1],
                "arg1": act_vec[2],
                "arg2": act_vec[3],
            },
            "dispatch": dispatch,
            "rl_policy": rl_policy,
            "telemetry": tel,
            "latency_ms": latency_ms,
        }


class NativePolicyHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        service: NativePolicyService,
        *,
        request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        max_concurrent_requests: int = MAX_CONCURRENT_REQUESTS,
        owns_service: bool = False,
    ):
        host = server_address[0]
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError(f"serve.py is strictly loopback-only (127.0.0.1/localhost), got {host!r}")
        self.service = service
        self._owns_service = bool(owns_service)
        self.request_timeout_s = float(request_timeout_s)
        self.concurrency_sem = threading.BoundedSemaphore(max(1, int(max_concurrent_requests)))
        super().__init__(server_address, _NativePolicyHandler)
        bound_port = self.server_address[1]
        self.allowed_hosts = frozenset({
            f"127.0.0.1:{bound_port}",
            f"localhost:{bound_port}",
            f"[::1]:{bound_port}",
        })

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            if self._owns_service:
                self.service.close()

    def process_request(self, request, client_address) -> None:
        # Acquire connection capacity BEFORE spawning any worker thread so stalled
        # slowloris connections cannot create unbounded threads.
        if not self.concurrency_sem.acquire(blocking=False):
            try:
                request.sendall(
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Connection: close\r\n"
                    b"Content-Length: 0\r\n\r\n"
                )
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.concurrency_sem.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.concurrency_sem.release()


class _NativePolicyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        self.timeout = self.server.request_timeout_s  # type: ignore[attr-defined]
        super().setup()

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _check_loopback_headers(self) -> bool:
        # Reject ANY Origin header presence (even empty "Origin: ") before routing.
        if any(k.lower() == "origin" for k in self.headers.keys()):
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"ok": False, "error": "Origin header rejected on loopback API"},
            )
            return False
        host_vals = self.headers.get_all("Host") or []
        if len(host_vals) != 1 or host_vals[0].strip().lower() not in self.server.allowed_hosts:  # type: ignore[attr-defined]
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"ok": False, "error": "Host header must match loopback server authority"},
            )
            return False
        return True

    def _read_json_body(self, *, allow_empty: bool = False) -> dict[str, Any] | None:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            if allow_empty:
                return {}
            self._send_json(HTTPStatus.LENGTH_REQUIRED, {"ok": False, "error": "Missing Content-Length"})
            return None
        try:
            n = int(raw_len)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid Content-Length"})
            return None
        if n < 0 or n > MAX_PAYLOAD_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"ok": False, "error": f"Payload size {n} outside 0..={MAX_PAYLOAD_BYTES}"},
            )
            return None
        if n == 0:
            if allow_empty:
                return {}
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Empty request body"})
            return None
        try:
            data = self.rfile.read(n)
        except TimeoutError:
            self._send_json(HTTPStatus.REQUEST_TIMEOUT, {"ok": False, "error": "Request body read timed out"})
            return None
        if len(data) != n:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Truncated request body"})
            return None
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid JSON: {exc}"})
            return None
        if not isinstance(parsed, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "JSON body must be an object"})
            return None
        return parsed

    def do_GET(self) -> None:
        if not self._check_loopback_headers():
            return
        if self.path == "/health":
            self._send_json(HTTPStatus.OK, self.server.service.health())  # type: ignore[attr-defined]
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {self.path}"})

    def do_POST(self) -> None:
        if not self._check_loopback_headers():
            return
        service: NativePolicyService = self.server.service  # type: ignore[attr-defined]
        if self.path == "/reset":
            body = self._read_json_body(allow_empty=True)
            if body is None:
                return
            try:
                self._send_json(HTTPStatus.OK, service.reset(body))
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return
        if self.path == "/act":
            body = self._read_json_body(allow_empty=False)
            if body is None:
                return
            try:
                self._send_json(HTTPStatus.OK, service.act(body))
            except SequenceConflictError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {self.path}"})


def create_server(
    checkpoint_path: str | Path | None = None,
    *,
    specialists: Mapping[str, str | Path] | None = None,
    host: str = "127.0.0.1",
    port: int = 8771,
    shard: str = "auto",
    device: str = "auto",
    deterministic: bool = True,
    lib_path: str | Path | None = None,
    telemetry_dir: str | Path | None = None,
    telemetry_compression: str = "auto",
    ticks_per_step: int = 3,
) -> NativePolicyHTTPServer:
    service = NativePolicyService(
        checkpoint_path,
        specialists=specialists,
        shard=shard,
        device=device,
        deterministic=deterministic,
        lib_path=lib_path,
        telemetry_dir=telemetry_dir,
        telemetry_compression=telemetry_compression,
        ticks_per_step=ticks_per_step,
    )
    try:
        return NativePolicyHTTPServer((host, port), service, owns_service=True)
    except Exception:
        service.close()
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Loopback HTTP policy server for DST Native RL v1.2 checkpoints (single or multi-specialist CUDA)."
    )
    parser.add_argument("--checkpoint", default=None, help="Path to a single dst_native_v1.2 .pt checkpoint.")
    parser.add_argument("--overworld-checkpoint", default=None, help="Optional Overworld specialist .pt checkpoint.")
    parser.add_argument("--caves-checkpoint", default=None, help="Optional Caves specialist .pt checkpoint.")
    parser.add_argument("--ag-checkpoint", default=None, help="Optional Ancient Guardian specialist .pt checkpoint.")
    parser.add_argument(
        "--models-dir",
        default=None,
        help="Optional directory containing overworld.pt, caves.pt, and/or ag.pt for automatic multi-specialist CUDA serving.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Loopback bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8771, help="TCP port (default: 8771).")
    parser.add_argument("--shard", choices=("auto", "overworld", "caves"), default="auto")
    parser.add_argument("--device", default="auto", help="Torch device: auto|cpu|mps|cuda.")
    parser.add_argument("--stochastic", action="store_true", help="Sample actions instead of greedy argmax.")
    parser.add_argument("--lib", default=None, help="Optional explicit path to libdst_rl.")
    parser.add_argument(
        "--telemetry-dir",
        default=None,
        help="Optional directory to export compact Telemetry v2 sidecars.",
    )
    parser.add_argument(
        "--telemetry-compression",
        choices=TELEMETRY_COMPRESSIONS,
        default="auto",
        help="Telemetry sidecar compression: auto (zstd if available else gzip), zstd, gzip, or none.",
    )
    parser.add_argument("--ticks-per-step", type=int, default=3, help="Sim ticks per step (default: 3 = 10 Hz).")
    args = parser.parse_args(argv)

    specialists: dict[str, Path] = {}
    if args.models_dir:
        mdir = Path(args.models_dir).expanduser().resolve()
        for key, fname in (("overworld", "overworld.pt"), ("caves", "caves.pt"), ("ag", "ag.pt")):
            cand = mdir / fname
            if cand.is_file():
                specialists[key] = cand
    if args.overworld_checkpoint:
        specialists["overworld"] = Path(args.overworld_checkpoint)
    if args.caves_checkpoint:
        specialists["caves"] = Path(args.caves_checkpoint)
    if args.ag_checkpoint:
        specialists["ag"] = Path(args.ag_checkpoint)
    if not args.checkpoint and not specialists:
        parser.error("provide --checkpoint, --models-dir, or at least one of --overworld/caves/ag-checkpoint")

    server = create_server(
        args.checkpoint,
        specialists=specialists or None,
        host=args.host,
        port=args.port,
        shard=args.shard,
        device=args.device,
        deterministic=not args.stochastic,
        lib_path=args.lib,
        telemetry_dir=args.telemetry_dir,
        telemetry_compression=args.telemetry_compression,
        ticks_per_step=args.ticks_per_step,
    )
    health = server.service.health()
    spec_summary = ",".join(f"{k}:{v['checkpoint_sha256'][:8]}" for k, v in health["specialists"].items())
    print(
        f"[dst_native_v1.2 serve] listening on http://{args.host}:{server.server_address[1]} "
        f"specialists=[{spec_summary}] device={health['device']} shard={health['shard']} "
        f"det={health['deterministic']} warmup_ms={health['warmup_ms']} "
        f"telemetry_suffix={health['telemetry_suffix']}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.service.flush_all()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
