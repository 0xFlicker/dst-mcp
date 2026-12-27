"""Zero-copy ctypes bridge to the Rust `libdst_ag_sim` cdylib vectorized arena simulator."""

from __future__ import annotations

import ctypes
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import (
    CRITIC_EXTRA_DIM,
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    FFI_ABI_VERSION,
    MOVE_ACTIONS,
    OBS_DIM,
    VERB_ACTIONS,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_lib_path() -> Path:
    if sys.platform == "darwin":
        name = "libdst_ag_sim.dylib"
    elif sys.platform.startswith("win"):
        name = "dst_ag_sim.dll"
    else:
        name = "libdst_ag_sim.so"
    return _repo_root() / "sim" / "dst-ag-sim" / "target" / "release" / name


MAX_VEC_ENVS = 65_536
MAX_UINT32 = (1 << 32) - 1


def _validate_int_range(name: str, value: object, lo: int, hi: int, exc_cls=ValueError) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise exc_cls(f"{name} must be an integer in [{lo}, {hi}], got {value!r}")
    iv = int(value)
    if iv < lo or iv > hi:
        raise exc_cls(f"{name} must be in [{lo}, {hi}], got {iv}")
    return iv


class CSimConfig(ctypes.Structure):
    _fields_ = [
        ("randomize", ctypes.c_uint8),
        ("spawn_ruins_nightmare", ctypes.c_uint8),
        ("torch_skill", ctypes.c_uint8),
        ("spawn_spiders", ctypes.c_uint8),
        ("require_chest_open", ctypes.c_uint8),
        ("auto_reset", ctypes.c_uint8),
        ("ticks_per_step", ctypes.c_uint8),
        ("spawn_idle_wakeup", ctypes.c_uint8),
        ("max_ticks", ctypes.c_uint32),
        ("pillar_jitter", ctypes.c_float),
        ("rtt_mean_ms", ctypes.c_float),
        ("rtt_jitter_ms", ctypes.c_float),
        ("rtt_min_ms", ctypes.c_float),
        ("rtt_max_ms", ctypes.c_float),
        ("dense_reward_scale", ctypes.c_float),
        ("start_hambat_freshness", ctypes.c_float),
        ("start_bluecaps", ctypes.c_int32),
        ("diverse_loadouts", ctypes.c_uint8),
        ("loadout_preset", ctypes.c_uint8),
        ("_pad0", ctypes.c_uint8),
        ("_pad1", ctypes.c_uint8),
    ]


class CEpisodeStats(ctypes.Structure):
    _fields_ = [
        ("finished", ctypes.c_uint8),
        ("outcome", ctypes.c_uint8),
        ("entered_phase2", ctypes.c_uint8),
        ("spiders_enabled", ctypes.c_uint8),
        ("sim_secs", ctypes.c_float),
        ("episode_return", ctypes.c_float),
        ("ag_damage", ctypes.c_float),
        ("ag_hp_end", ctypes.c_float),
        ("wilson_hp_end", ctypes.c_float),
        ("wilson_san_end", ctypes.c_float),
        ("lantern_pct_end", ctypes.c_float),
        ("ag_hits_landed", ctypes.c_uint32),
        ("column_stuns", ctypes.c_uint32),
        ("leap_stuns", ctypes.c_uint32),
        ("shadow_kills", ctypes.c_uint32),
        ("spider_kills", ctypes.c_uint32),
        ("ag_hits_taken", ctypes.c_uint32),
        ("shadow_hits_taken", ctypes.c_uint32),
        ("spider_hits_taken", ctypes.c_uint32),
        ("cavein_hits_taken", ctypes.c_uint32),
        ("tentacle_hits_taken", ctypes.c_uint32),
        ("charlie_hits", ctypes.c_uint32),
        ("verbs_issued", ctypes.c_uint32),
        ("verbs_ok", ctypes.c_uint32),
        ("takeovers", ctypes.c_uint32),
        ("hats_left", ctypes.c_uint32),
        ("bulbs_left", ctypes.c_uint32),
        ("torches_left", ctypes.c_uint32),
        ("glows_left", ctypes.c_uint32),
        ("blues_left", ctypes.c_uint32),
        ("grass_left", ctypes.c_uint32),
        ("twigs_left", ctypes.c_uint32),
        ("skins_left", ctypes.c_uint32),
        ("charges_started", ctypes.c_uint32),
        ("_pad_stats", ctypes.c_uint32),
        ("seed", ctypes.c_uint64),
    ]


@dataclass
class SimConfigSpec:
    randomize: bool = False
    spawn_ruins_nightmare: bool = False
    torch_skill: bool = True
    spawn_spiders: bool = True
    require_chest_open: bool = True
    auto_reset: bool = True
    ticks_per_step: int = 3
    spawn_idle_wakeup: bool = False
    max_ticks: int = 0
    pillar_jitter: float = -1.0
    rtt_mean_ms: float = -1.0
    rtt_jitter_ms: float = -1.0
    rtt_min_ms: float = -1.0
    rtt_max_ms: float = -1.0
    dense_reward_scale: float = 1.0
    start_hambat_freshness: float = -1.0
    start_bluecaps: int = -1
    diverse_loadouts: bool = False
    loadout_preset: int = 0

    def to_c(self) -> CSimConfig:
        max_ticks = _validate_int_range("max_ticks", self.max_ticks, 0, MAX_UINT32)
        tps = _validate_int_range("ticks_per_step", self.ticks_per_step, 0, 6)
        blues = _validate_int_range("start_bluecaps", self.start_bluecaps, -1, 64)
        preset = _validate_int_range("loadout_preset", self.loadout_preset, 0, 5)
        return CSimConfig(
            randomize=1 if self.randomize else 0,
            spawn_ruins_nightmare=1 if self.spawn_ruins_nightmare else 0,
            torch_skill=1 if self.torch_skill else 0,
            spawn_spiders=1 if self.spawn_spiders else 0,
            require_chest_open=1 if self.require_chest_open else 0,
            auto_reset=1 if self.auto_reset else 0,
            ticks_per_step=tps,
            spawn_idle_wakeup=1 if self.spawn_idle_wakeup else 0,
            max_ticks=max_ticks,
            pillar_jitter=float(self.pillar_jitter),
            rtt_mean_ms=float(self.rtt_mean_ms),
            rtt_jitter_ms=float(self.rtt_jitter_ms),
            rtt_min_ms=float(self.rtt_min_ms),
            rtt_max_ms=float(self.rtt_max_ms),
            dense_reward_scale=float(self.dense_reward_scale),
            start_hambat_freshness=float(self.start_hambat_freshness),
            start_bluecaps=blues,
            diverse_loadouts=1 if self.diverse_loadouts else 0,
            loadout_preset=preset,
            _pad0=0,
            _pad1=0,
        )


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def _validate_sim_lib(lib: object) -> None:
    """Validate ABI version, dimensions, and Truth Gate #6 schema/engine hashes."""
    abi = lib.dst_sim_abi_version()
    obs_dim = lib.dst_sim_obs_dim()
    c_dim = lib.dst_sim_critic_extra_dim()
    m_act = lib.dst_sim_move_actions()
    v_act = lib.dst_sim_verb_actions()
    obs_hash = lib.dst_sim_obs_schema_hash()
    eng_fp = lib.dst_sim_engine_fingerprint()

    if abi != FFI_ABI_VERSION:
        raise RuntimeError(f"dst-ag-sim ABI mismatch: lib={abi} expected={FFI_ABI_VERSION}")
    if (obs_dim, c_dim, m_act, v_act) != (OBS_DIM, CRITIC_EXTRA_DIM, MOVE_ACTIONS, VERB_ACTIONS):
        raise RuntimeError(
            f"dst-ag-sim dim mismatch: lib=({obs_dim},{c_dim},{m_act},{v_act}) "
            f"expected=({OBS_DIM},{CRITIC_EXTRA_DIM},{MOVE_ACTIONS},{VERB_ACTIONS})"
        )
    if obs_hash != EXPECTED_OBS_SCHEMA_HASH or eng_fp != EXPECTED_ENGINE_FINGERPRINT:
        raise RuntimeError(
            f"Truth Gate #6 SHA lock mismatch! "
            f"lib=(obs_schema={obs_hash:016x}, fingerprint={eng_fp:016x}) vs "
            f"expected=(obs_schema={EXPECTED_OBS_SCHEMA_HASH:016x}, fingerprint={EXPECTED_ENGINE_FINGERPRINT:016x}). "
            "Rebuild libdst_ag_sim or update pinned hashes intentionally."
        )


def _alloc_fixed_buffer(ctype, shape: tuple[int, ...], dtype) -> tuple[bytearray, memoryview, ctypes.Array, np.ndarray]:
    """Allocate a pinned, 16-byte-aligned backing bytearray exported via a non-owning ctypes.Array
    and non-owning NumPy view. Because the ctypes array does not own the memory (`ctypes.resize`
    raises ValueError) and holds an active buffer export on the bytearray (`bytearray.clear/resize`
    raises BufferError), neither the view nor any `.base` ancestor can be resized or relocated."""
    n_elems = 1
    for dim in shape:
        n_elems *= dim
    nbytes = n_elems * ctypes.sizeof(ctype)
    align = max(16, ctypes.alignment(ctype))
    backing = bytearray(nbytes + align)
    base_addr = ctypes.addressof(ctypes.c_char.from_buffer(backing))
    pad = (-base_addr) % align
    mv = memoryview(backing)[pad : pad + nbytes]
    raw = (ctype * n_elems).from_buffer(mv)
    arr = np.frombuffer(raw, dtype=dtype).reshape(shape)
    return backing, mv, raw, arr


def load_sim_lib(lib_path: Optional[Path] = None) -> ctypes.CDLL:
    path = Path(lib_path) if lib_path is not None else _default_lib_path()
    path = path.resolve()
    if path in _LIB_CACHE:
        return _LIB_CACHE[path]
    if not path.is_file():
        raise FileNotFoundError(
            f"Compiled Rust simulator library not found at {path}. "
            "Build it with: cargo build --release --manifest-path sim/dst-ag-sim/Cargo.toml"
        )
    lib = ctypes.CDLL(str(path))

    # Schema & ABI lock symbols
    lib.dst_sim_abi_version.restype = ctypes.c_uint32
    lib.dst_sim_obs_dim.restype = ctypes.c_uint32
    lib.dst_sim_critic_extra_dim.restype = ctypes.c_uint32
    lib.dst_sim_move_actions.restype = ctypes.c_uint32
    lib.dst_sim_verb_actions.restype = ctypes.c_uint32
    lib.dst_sim_obs_schema_hash.restype = ctypes.c_uint64
    lib.dst_sim_engine_fingerprint.restype = ctypes.c_uint64

    _validate_sim_lib(lib)

    # VecEnv signatures
    lib.dst_vec_env_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(CSimConfig)]
    lib.dst_vec_env_create.restype = ctypes.c_void_p

    lib.dst_vec_env_destroy.argtypes = [ctypes.c_void_p]
    lib.dst_vec_env_destroy.restype = None

    lib.dst_vec_env_set_dense_reward_scale.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.dst_vec_env_set_dense_reward_scale.restype = ctypes.c_int32

    lib.dst_vec_env_reset.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.dst_vec_env_reset.restype = ctypes.c_int32

    lib.dst_vec_env_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(CEpisodeStats),
    ]
    lib.dst_vec_env_step.restype = ctypes.c_int32

    lib.dst_vec_env_get_stats.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(CEpisodeStats)]
    lib.dst_vec_env_get_stats.restype = ctypes.c_int32

    # Scripted baseline signatures
    lib.dst_baseline_create.argtypes = []
    lib.dst_baseline_create.restype = ctypes.c_void_p
    lib.dst_baseline_destroy.argtypes = [ctypes.c_void_p]
    lib.dst_baseline_destroy.restype = None
    lib.dst_baseline_reset.argtypes = [ctypes.c_void_p]
    lib.dst_baseline_reset.restype = ctypes.c_int32
    lib.dst_baseline_act.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.dst_baseline_act.restype = ctypes.c_int32

    # Replay recorder signatures
    lib.dst_replay_create.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
    lib.dst_replay_create.restype = ctypes.c_void_p
    lib.dst_replay_destroy.argtypes = [ctypes.c_void_p]
    lib.dst_replay_destroy.restype = None
    lib.dst_replay_capture.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.dst_replay_capture.restype = ctypes.c_int32
    lib.dst_replay_record_event.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.dst_replay_record_event.restype = ctypes.c_int32
    lib.dst_replay_write.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.dst_replay_write.restype = ctypes.c_int32

    _LIB_CACHE[path] = lib
    return lib


def episode_stats_to_dict(st: CEpisodeStats) -> dict:
    return {
        "finished": bool(st.finished),
        "outcome": int(st.outcome),
        "entered_phase2": bool(st.entered_phase2),
        "spiders_enabled": bool(st.spiders_enabled),
        "sim_secs": float(st.sim_secs),
        "episode_return": float(st.episode_return),
        "ag_damage": float(st.ag_damage),
        "ag_hp_end": float(st.ag_hp_end),
        "wilson_hp_end": float(st.wilson_hp_end),
        "wilson_san_end": float(st.wilson_san_end),
        "lantern_pct_end": float(st.lantern_pct_end),
        "ag_hits_landed": int(st.ag_hits_landed),
        "column_stuns": int(st.column_stuns),
        "leap_stuns": int(st.leap_stuns),
        "shadow_kills": int(st.shadow_kills),
        "spider_kills": int(st.spider_kills),
        "ag_hits_taken": int(st.ag_hits_taken),
        "shadow_hits_taken": int(st.shadow_hits_taken),
        "spider_hits_taken": int(st.spider_hits_taken),
        "cavein_hits_taken": int(st.cavein_hits_taken),
        "tentacle_hits_taken": int(st.tentacle_hits_taken),
        "charlie_hits": int(st.charlie_hits),
        "verbs_issued": int(st.verbs_issued),
        "verbs_ok": int(st.verbs_ok),
        "takeovers": int(st.takeovers),
        "hats_left": int(st.hats_left),
        "bulbs_left": int(st.bulbs_left),
        "torches_left": int(st.torches_left),
        "glows_left": int(st.glows_left),
        "blues_left": int(st.blues_left),
        "grass_left": int(st.grass_left),
        "twigs_left": int(st.twigs_left),
        "skins_left": int(st.skins_left),
        "charges_started": int(st.charges_started),
        "seed": int(st.seed),
    }


class ArenaVecEnv:
    """High-throughput vectorized Rust Ancient Guardian arena environment."""

    def __init__(
        self,
        num_envs: int,
        num_threads: int = 8,
        config: Optional[SimConfigSpec] = None,
        with_critic_extra: bool = True,
        lib_path: Optional[Path] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._handle = None
        self.num_envs = _validate_int_range("num_envs", num_envs, 1, MAX_VEC_ENVS)
        self.num_threads = _validate_int_range("num_threads", num_threads, 0, MAX_VEC_ENVS)
        self.lib = load_sim_lib(lib_path)
        self.config = config if config is not None else SimConfigSpec()
        self.with_critic_extra = bool(with_critic_extra)

        c_cfg = self.config.to_c()
        self._handle = self.lib.dst_vec_env_create(
            ctypes.c_uint32(self.num_envs),
            ctypes.c_uint32(self.num_threads),
            ctypes.byref(c_cfg),
        )
        if not self._handle:
            raise RuntimeError(f"dst_vec_env_create failed for num_envs={num_envs}, cfg={self.config}")

        # Pre-allocated pinned backing bytearrays exported through non-owning ctypes Arrays and
        # non-owning NumPy views. Active buffer exports prevent bytearray resizing (BufferError),
        # non-owning ctypes arrays reject `ctypes.resize` (ValueError), and non-owning views reject
        # `ndarray.resize(..., refcheck=False)` (ValueError).
        self._pinned_storage: list[object] = []

        def alloc(ctype, shape: tuple[int, ...], dtype) -> tuple[ctypes.Array, np.ndarray]:
            backing, mv, raw, view = _alloc_fixed_buffer(ctype, shape, dtype)
            self._pinned_storage.append((backing, mv))
            return raw, view

        self._obs_raw, self._obs_view = alloc(ctypes.c_float, (self.num_envs, OBS_DIM), np.float32)
        if self.with_critic_extra:
            self._critic_extra_raw, self._critic_extra_view = alloc(
                ctypes.c_float, (self.num_envs, CRITIC_EXTRA_DIM), np.float32
            )
        else:
            self._critic_extra_raw = None
            self._critic_extra_view = None
        self._move_mask_raw, self._move_mask_view = alloc(
            ctypes.c_uint8, (self.num_envs, MOVE_ACTIONS), np.uint8
        )
        self._verb_mask_raw, self._verb_mask_view = alloc(
            ctypes.c_uint8, (self.num_envs, VERB_ACTIONS), np.uint8
        )
        self._rewards_raw, self._rewards_view = alloc(
            ctypes.c_float, (self.num_envs,), np.float32
        )
        self._dones_raw, self._dones_view = alloc(
            ctypes.c_uint8, (self.num_envs,), np.uint8
        )
        self._outcomes_raw, self._outcomes_view = alloc(
            ctypes.c_uint8, (self.num_envs,), np.uint8
        )

        self._stats_buf = (CEpisodeStats * self.num_envs)()
        self._seeds_raw, self._seeds_buf = alloc(
            ctypes.c_uint64, (self.num_envs,), np.uint64
        )
        self._move_in_raw, self._move_in = alloc(
            ctypes.c_uint8, (self.num_envs,), np.uint8
        )
        self._verb_in_raw, self._verb_in = alloc(
            ctypes.c_uint8, (self.num_envs,), np.uint8
        )

    def _fresh_view(self, raw: ctypes.Array, shape: tuple[int, ...], dtype) -> np.ndarray:
        # Construct a fresh non-owning ndarray directly from the ctypes buffer so mutating the
        # returned array OR its `.base` with a same-size `.resize(..., refcheck=False)` cannot
        # touch the environment's private canonical views.
        return np.frombuffer(raw, dtype=dtype).reshape(shape)

    @property
    def obs(self) -> np.ndarray:
        return self._fresh_view(self._obs_raw, (self.num_envs, OBS_DIM), np.float32)

    @property
    def critic_extra(self) -> Optional[np.ndarray]:
        if self._critic_extra_raw is None:
            return None
        return self._fresh_view(self._critic_extra_raw, (self.num_envs, CRITIC_EXTRA_DIM), np.float32)

    @property
    def move_mask(self) -> np.ndarray:
        return self._fresh_view(self._move_mask_raw, (self.num_envs, MOVE_ACTIONS), np.uint8)

    @property
    def verb_mask(self) -> np.ndarray:
        return self._fresh_view(self._verb_mask_raw, (self.num_envs, VERB_ACTIONS), np.uint8)

    @property
    def rewards(self) -> np.ndarray:
        return self._fresh_view(self._rewards_raw, (self.num_envs,), np.float32)

    @property
    def dones(self) -> np.ndarray:
        return self._fresh_view(self._dones_raw, (self.num_envs,), np.uint8)

    @property
    def outcomes(self) -> np.ndarray:
        return self._fresh_view(self._outcomes_raw, (self.num_envs,), np.uint8)

    def _critic_ptr(self):
        if self._critic_extra_raw is None:
            return ctypes.POINTER(ctypes.c_float)()
        return self._critic_extra_raw

    def _verify_backing_capacities(self) -> None:
        if len(self._obs_raw) != self.num_envs * OBS_DIM:
            raise RuntimeError("Native obs buffer capacity invariant violated")
        if self._critic_extra_raw is not None and len(self._critic_extra_raw) != self.num_envs * CRITIC_EXTRA_DIM:
            raise RuntimeError("Native critic_extra buffer capacity invariant violated")
        if len(self._move_mask_raw) != self.num_envs * MOVE_ACTIONS:
            raise RuntimeError("Native move_mask buffer capacity invariant violated")
        if len(self._verb_mask_raw) != self.num_envs * VERB_ACTIONS:
            raise RuntimeError("Native verb_mask buffer capacity invariant violated")
        if len(self._rewards_raw) != self.num_envs or len(self._dones_raw) != self.num_envs or len(self._outcomes_raw) != self.num_envs:
            raise RuntimeError("Native scalar output buffer capacity invariant violated")

    def set_dense_reward_scale(self, scale: float) -> None:
        with self._lock:
            if not self._handle:
                raise RuntimeError("ArenaVecEnv is closed")
            rc = self.lib.dst_vec_env_set_dense_reward_scale(self._handle, ctypes.c_float(scale))
            if rc != 0:
                raise RuntimeError(f"dst_vec_env_set_dense_reward_scale({scale}) failed: rc={rc}")

    def reset(self, seeds: Sequence[int] | np.ndarray) -> tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
        arr = np.asarray(seeds, dtype=np.uint64)
        if arr.shape != (self.num_envs,):
            raise ValueError(f"Expected {self.num_envs} seeds, got shape {arr.shape}")
        with self._lock:
            if not self._handle:
                raise RuntimeError("ArenaVecEnv is closed")
            self._verify_backing_capacities()
            np.copyto(self._seeds_buf, arr)
            rc = self.lib.dst_vec_env_reset(
                self._handle,
                self._seeds_raw,
                self._obs_raw,
                self._critic_ptr(),
                self._move_mask_raw,
                self._verb_mask_raw,
            )
            if rc != 0:
                raise RuntimeError(f"dst_vec_env_reset failed: rc={rc}")
            return (
                self.obs,
                self.critic_extra,
                self.move_mask,
                self.verb_mask,
            )

    def step(
        self,
        moves: np.ndarray | Sequence[int],
        verbs: np.ndarray | Sequence[int],
        collect_stats: bool = True,
    ) -> tuple[
        np.ndarray,
        Optional[np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[dict],
    ]:
        m_arr = np.asarray(moves, dtype=np.uint8)
        v_arr = np.asarray(verbs, dtype=np.uint8)
        if m_arr.shape != (self.num_envs,) or v_arr.shape != (self.num_envs,):
            raise ValueError(f"Action shapes must be ({self.num_envs},), got {m_arr.shape}, {v_arr.shape}")
        with self._lock:
            if not self._handle:
                raise RuntimeError("ArenaVecEnv is closed")
            self._verify_backing_capacities()
            np.copyto(self._move_in, m_arr)
            np.copyto(self._verb_in, v_arr)

            stats_ptr = self._stats_buf if collect_stats else ctypes.POINTER(CEpisodeStats)()
            rc = self.lib.dst_vec_env_step(
                self._handle,
                self._move_in_raw,
                self._verb_in_raw,
                self._obs_raw,
                self._critic_ptr(),
                self._rewards_raw,
                self._dones_raw,
                self._outcomes_raw,
                self._move_mask_raw,
                self._verb_mask_raw,
                stats_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"dst_vec_env_step failed: rc={rc}")

            finished_stats: list[dict] = []
            if collect_stats and np.any(self._dones_view):
                done_indices = np.nonzero(self._dones_view)[0]
                for idx in done_indices:
                    st = self._stats_buf[int(idx)]
                    if st.finished:
                        d = episode_stats_to_dict(st)
                        d["env_idx"] = int(idx)
                        finished_stats.append(d)

            return (
                self.obs,
                self.critic_extra,
                self.rewards,
                self.dones,
                self.outcomes,
                self.move_mask,
                self.verb_mask,
                finished_stats,
            )

    def get_stats(self, env_idx: int) -> dict:
        idx = _validate_int_range("env_idx", env_idx, 0, self.num_envs - 1, exc_cls=IndexError)
        with self._lock:
            if not self._handle:
                raise RuntimeError("ArenaVecEnv is closed")
            st = CEpisodeStats()
            rc = self.lib.dst_vec_env_get_stats(self._handle, ctypes.c_uint32(idx), ctypes.byref(st))
            if rc != 0:
                raise RuntimeError(f"dst_vec_env_get_stats({idx}) failed: rc={rc}")
            return episode_stats_to_dict(st)

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            handle = getattr(self, "_handle", None)
            if handle:
                self._handle = None
                self.lib.dst_vec_env_destroy(handle)

    def __copy__(self):
        raise TypeError("ArenaVecEnv owns a native handle and cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError("ArenaVecEnv owns a native handle and cannot be copied")

    def __reduce__(self):
        raise TypeError("ArenaVecEnv owns a native handle and cannot be pickled")

    def __reduce_ex__(self, protocol):
        raise TypeError("ArenaVecEnv owns a native handle and cannot be pickled")

    def __enter__(self) -> "ArenaVecEnv":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class ScriptedBaselineBatch:
    """Batch of stateful Rust ScriptedBaseline agents for Behavior Runner comparison."""

    def __init__(self, num_envs: int, lib_path: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self._handles: list = []
        self.num_envs = _validate_int_range("num_envs", num_envs, 0, MAX_VEC_ENVS)
        self.lib = load_sim_lib(lib_path)
        handles = [self.lib.dst_baseline_create() for _ in range(self.num_envs)]
        if any(not h for h in handles):
            for h in handles:
                if h:
                    self.lib.dst_baseline_destroy(h)
            raise RuntimeError("dst_baseline_create failed")
        self._handles = handles

    def reset_env(self, idx: int) -> None:
        with self._lock:
            if not self._handles:
                raise RuntimeError("ScriptedBaselineBatch is closed")
            v_idx = _validate_int_range("idx", idx, 0, len(self._handles) - 1, exc_cls=IndexError)
            rc = self.lib.dst_baseline_reset(self._handles[v_idx])
            if rc != 0:
                raise RuntimeError(f"dst_baseline_reset failed: rc={rc}")

    def act_batch(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        obs_raw = np.asarray(obs)
        if obs_raw.ndim != 2 or obs_raw.shape != (self.num_envs, OBS_DIM):
            raise ValueError(
                f"Expected obs shape ({self.num_envs}, {OBS_DIM}), got {obs_raw.shape}"
            )
        obs_c = np.require(obs_raw, dtype=np.float32, requirements=("C", "A"))
        if obs_c.shape != (self.num_envs, OBS_DIM) or not (obs_c.flags.c_contiguous and obs_c.flags.aligned):
            raise ValueError("Failed to prepare aligned C-contiguous float32 observation buffer")
        with self._lock:
            if len(self._handles) != self.num_envs:
                raise RuntimeError("ScriptedBaselineBatch is closed")
            moves = np.zeros((self.num_envs,), dtype=np.uint8)
            verbs = np.zeros((self.num_envs,), dtype=np.uint8)
            mv = ctypes.c_uint8(0)
            vb = ctypes.c_uint8(0)
            for i in range(self.num_envs):
                row_ptr = obs_c[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                rc = self.lib.dst_baseline_act(self._handles[i], row_ptr, ctypes.byref(mv), ctypes.byref(vb))
                if rc != 0:
                    raise RuntimeError(f"dst_baseline_act failed at {i}: rc={rc}")
                moves[i] = mv.value
                verbs[i] = vb.value
            return moves, verbs

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            handles = getattr(self, "_handles", None)
            if handles:
                self._handles = []
                for h in handles:
                    if h:
                        self.lib.dst_baseline_destroy(h)

    def __copy__(self):
        raise TypeError("ScriptedBaselineBatch owns native handles and cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError("ScriptedBaselineBatch owns native handles and cannot be copied")

    def __reduce__(self):
        raise TypeError("ScriptedBaselineBatch owns native handles and cannot be pickled")

    def __reduce_ex__(self, protocol):
        raise TypeError("ScriptedBaselineBatch owns native handles and cannot be pickled")

    def __enter__(self) -> "ScriptedBaselineBatch":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class ReplayRecorder:
    """Records a live episode from `ArenaVecEnv` into the exact `SimReplay` JSON format for `sim/viewer/index.html`."""

    def __init__(self, vec_env: ArenaVecEnv, env_idx: int, label: str) -> None:
        self._lock = threading.RLock()
        self._handle = None
        self.vec_env = vec_env
        self.env_idx = _validate_int_range("env_idx", env_idx, 0, vec_env.num_envs - 1, exc_cls=IndexError)
        self.lib = vec_env.lib
        b_label = label.encode("utf-8")
        with self._lock, self.vec_env._lock:
            if not self.vec_env._handle:
                raise RuntimeError("ArenaVecEnv is closed")
            self._handle = self.lib.dst_replay_create(
                self.vec_env._handle,
                ctypes.c_uint32(self.env_idx),
                b_label,
                ctypes.c_size_t(len(b_label)),
            )
            if not self._handle:
                raise RuntimeError(f"dst_replay_create failed for env_idx={env_idx}")

    def capture(self, move_dir: int, verb: int, note: str = "") -> None:
        mv = _validate_int_range("move_dir", move_dir, 0, MOVE_ACTIONS - 1)
        vb = _validate_int_range("verb", verb, 0, VERB_ACTIONS - 1)
        b_note = note.encode("utf-8")
        with self._lock, self.vec_env._lock:
            if not self._handle:
                raise RuntimeError("ReplayRecorder is closed")
            if not self.vec_env._handle:
                raise RuntimeError("ArenaVecEnv is closed")
            rc = self.lib.dst_replay_capture(
                self._handle,
                self.vec_env._handle,
                ctypes.c_uint32(self.env_idx),
                ctypes.c_uint8(mv),
                ctypes.c_uint8(vb),
                b_note,
                ctypes.c_size_t(len(b_note)),
            )
            if rc != 0:
                raise RuntimeError(f"dst_replay_capture failed: rc={rc}")

    def record_event(self, kind: str, detail: str) -> None:
        bk = kind.encode("utf-8")
        bd = detail.encode("utf-8")
        with self._lock, self.vec_env._lock:
            if not self._handle:
                raise RuntimeError("ReplayRecorder is closed")
            if not self.vec_env._handle:
                raise RuntimeError("ArenaVecEnv is closed")
            rc = self.lib.dst_replay_record_event(
                self._handle,
                self.vec_env._handle,
                ctypes.c_uint32(self.env_idx),
                bk,
                ctypes.c_size_t(len(bk)),
                bd,
                ctypes.c_size_t(len(bd)),
            )
            if rc != 0:
                raise RuntimeError(f"dst_replay_record_event failed: rc={rc}")

    def write(self, outcome: str, path: Path | str) -> None:
        bo = outcome.encode("utf-8")
        bp = str(path).encode("utf-8")
        with self._lock:
            if not self._handle:
                raise RuntimeError("ReplayRecorder is closed")
            rc = self.lib.dst_replay_write(
                self._handle,
                bo,
                ctypes.c_size_t(len(bo)),
                bp,
                ctypes.c_size_t(len(bp)),
            )
            if rc != 0:
                raise RuntimeError(f"dst_replay_write({path}) failed: rc={rc}")

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            handle = getattr(self, "_handle", None)
            if handle:
                self._handle = None
                self.lib.dst_replay_destroy(handle)

    def __copy__(self):
        raise TypeError("ReplayRecorder owns a native handle and cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError("ReplayRecorder owns a native handle and cannot be copied")

    def __reduce__(self):
        raise TypeError("ReplayRecorder owns a native handle and cannot be pickled")

    def __reduce_ex__(self, protocol):
        raise TypeError("ReplayRecorder owns a native handle and cannot be pickled")

    def __enter__(self) -> "ReplayRecorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
