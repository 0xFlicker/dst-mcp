"""Zero-copy `ctypes` vectorized wrapper over the Rust `dst_combat_sim` cdylib (`combat_v2`).

Matches the frozen C-ABI in `docs/COMBAT_ONTOLOGY.md` §4.5 and enforces exact
`combat_schema_hash()`, `combat_engine_fingerprint()`, `combat_abi_dims()`, and
`DSTCA001` arena bank SHA-256 verification on startup.

Supports both:
- Native compiled Rust DLL (`sim/dst-combat-sim/target/release/dst_combat_sim.dll`)
- Clean mockable interface (`CombatVecEnvBase`) for unit tests before DLL compilation.
"""

from __future__ import annotations

import ctypes
import json
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from . import (
    EXPECTED_ARENA_BANK_SHA256,
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    MOVE_ACTIONS,
    NUM_HAZARD_KINDS,
    NUM_SPECIES,
    NUM_UNIFIED_ANIMS,
    OBS_DIM,
    SCENARIO_COUNT,
    SHARD_CAVES_SCENARIO_IDS,
    SHARD_SURFACE_SCENARIO_IDS,
    VERB_ACTIONS,
    sha256_file,
)

MAX_VEC_ENVS = 65_536


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_combat_lib_path() -> Path:
    if sys.platform == "darwin":
        name = "libdst_combat_sim.dylib"
    elif sys.platform.startswith("win"):
        name = "dst_combat_sim.dll"
    else:
        name = "libdst_combat_sim.so"
    primary = _repo_root() / "sim" / "dst-combat-sim" / "target" / "release" / name
    if primary.is_file():
        return primary
    alt = _repo_root() / ".local" / "combat_train" / name
    if alt.is_file():
        return alt
    return primary


def default_arena_bank_path(split: str = "train") -> Path:
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be 'train', 'val', or 'test', got {split!r}")
    return _repo_root() / ".local" / "combat_arenas" / f"{split}.bin"


def load_arena_bank_bytes(
    split: str = "train",
    path: Optional[Path | str] = None,
    verify_sha256: bool = True,
) -> bytes:
    """Load `DSTCA001` binary arena bank bytes, verifying SHA-256 against frozen manifest lock."""
    p = Path(path) if path is not None else default_arena_bank_path(split)
    if not p.is_file():
        raise FileNotFoundError(
            f"Arena bank not found at {p}. Run `sim/combat_train/extract_arenas.py` first."
        )
    if verify_sha256 and p.name in EXPECTED_ARENA_BANK_SHA256:
        actual = sha256_file(p)
        expected = EXPECTED_ARENA_BANK_SHA256[p.name]
        if actual != expected:
            raise RuntimeError(
                f"Arena bank {p} SHA-256 mismatch: actual={actual} expected={expected}"
            )
    return p.read_bytes()


def _validate_int_range(name: str, value: object, lo: int, hi: int, exc_cls=ValueError) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise exc_cls(f"{name} must be an integer in [{lo}, {hi}], got {value!r}")
    iv = int(value)
    if iv < lo or iv > hi:
        raise exc_cls(f"{name} must be in [{lo}, {hi}], got {iv}")
    return iv


# ---------------------------------------------------------------------------
# Frozen C-ABI `#[repr(C)]` Structs (`docs/COMBAT_ONTOLOGY.md` §4.5)
# ---------------------------------------------------------------------------


class CAbiDims(ctypes.Structure):
    _fields_ = [
        ("obs_dim", ctypes.c_uint32),
        ("move_actions", ctypes.c_uint32),
        ("verb_actions", ctypes.c_uint32),
        ("num_species", ctypes.c_uint32),
        ("num_hazard_kinds", ctypes.c_uint32),
        ("num_unified_anims", ctypes.c_uint32),
    ]


class CStepInfo(ctypes.Structure):
    """Per-env step/episode summary struct (`#[repr(C)]`)."""

    _fields_ = [
        ("won", ctypes.c_uint8),
        ("died", ctypes.c_uint8),
        ("escaped", ctypes.c_uint8),
        ("timed_out", ctypes.c_uint8),
        ("hits_taken", ctypes.c_uint16),
        ("hits_landed", ctypes.c_uint16),
        ("kills", ctypes.c_uint16),
        ("mobs_remaining", ctypes.c_uint16),
        ("hp_end", ctypes.c_float),
        ("dmg_taken", ctypes.c_float),
        ("armor_lost", ctypes.c_float),
        ("steps", ctypes.c_uint32),
        ("scenario_id", ctypes.c_uint32),
        ("arena_id", ctypes.c_uint32),
        ("illegal_action_attempts", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("reserved", ctypes.c_uint32 * 6),
    ]


def step_info_to_dict(st: CStepInfo, env_idx: Optional[int] = None) -> dict[str, Any]:
    d: dict[str, Any] = {
        "won": bool(st.won),
        "died": bool(st.died),
        "escaped": bool(st.escaped),
        "timed_out": bool(st.timed_out),
        "hits_taken": int(st.hits_taken),
        "hits_landed": int(st.hits_landed),
        "kills": int(st.kills),
        "mobs_remaining": int(st.mobs_remaining),
        "hp_end": float(st.hp_end),
        "dmg_taken": float(st.dmg_taken),
        "armor_lost": float(st.armor_lost),
        "steps": int(st.steps),
        "scenario_id": int(st.scenario_id),
        "arena_id": int(st.arena_id),
        "illegal_action_attempts": int(st.illegal_action_attempts),
        "flags": int(st.flags),
    }
    if env_idx is not None:
        d["env_idx"] = int(env_idx)
    return d


@dataclass
class CombatSimConfig:
    """JSON-serialized configuration passed to `combat_pool_create`."""

    stage: int = 1
    split: str = "train"
    auto_reset: bool = True
    randomize: bool = True
    rtt_mean_ms: float = 210.0
    rtt_jitter_ms: float = 70.0
    rtt_min_ms: float = 140.0
    rtt_max_ms: float = 290.0
    ticks_per_step: int = 3  # 3 = 10 Hz (100 ms), 2 = 15 Hz (66.7 ms native Lua)
    max_steps: Optional[int] = None  # None/0 honors each scenario's true time budget (45s/120s/200s/240s/260s)
    heal_allowed: Optional[bool] = None
    allow_panflute: Optional[bool] = None
    allow_incombat_craft: Optional[bool] = None
    scenario_id: Optional[int] = None
    scenario_filter: Optional[str] = None
    species_filter: Optional[int] = None
    goal_mode_override: Optional[int] = None
    scenario_weights: Optional[dict[str, float]] = None
    record_replay: Optional[bool] = None
    # `rev 13` optional Glass-Cannon & hygiene shaping hooks (strictly None/OFF by default for Val & Locked Test!)
    glass_cannon_mode: Optional[bool] = None
    glass_cannon_hit_penalty: Optional[float] = None
    glass_cannon_zero_hit_bonus: Optional[float] = None
    glass_cannon_max_hits: Optional[int] = None
    swap_thrash_penalty: Optional[float] = None
    craft_waste_penalty: Optional[float] = None

    def to_json_bytes(self) -> bytes:
        tps = _validate_int_range("ticks_per_step", self.ticks_per_step, 1, 6)
        d = {k: v for k, v in asdict(self).items() if v is not None}
        d["ticks_per_step"] = tps
        return json.dumps(d, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# Aligned Non-Owning Fixed Buffer Allocation (Zero-Copy FFI)
# ---------------------------------------------------------------------------


def _alloc_fixed_buffer(
    ctype,
    shape: tuple[int, ...],
    dtype,
) -> tuple[bytearray, memoryview, ctypes.Array, np.ndarray]:
    n_elems = 1
    for dim in shape:
        n_elems *= dim
    nbytes = n_elems * ctypes.sizeof(ctype)
    align = max(32, ctypes.alignment(ctype))  # 32-byte AVX2 aligned
    backing = bytearray(nbytes + align)
    base_addr = ctypes.addressof(ctypes.c_char.from_buffer(backing))
    pad = (-base_addr) % align
    mv = memoryview(backing)[pad : pad + nbytes]
    raw = (ctype * n_elems).from_buffer(mv)
    arr = np.frombuffer(raw, dtype=dtype).reshape(shape)
    return backing, mv, raw, arr


# ---------------------------------------------------------------------------
# Library Loader & SHA/Fingerprint Lock Verification
# ---------------------------------------------------------------------------

_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def _validate_combat_lib(
    lib: Any,
    *,
    expected_obs_schema_hash: int = EXPECTED_OBS_SCHEMA_HASH,
    expected_engine_fingerprint: int = EXPECTED_ENGINE_FINGERPRINT,
) -> dict[str, int]:
    """Validate `combat_v2` C-ABI dims, schema hash, and engine fingerprint."""
    obs_hash = int(lib.combat_schema_hash())
    eng_fp = int(lib.combat_engine_fingerprint())

    dims = CAbiDims()
    lib.combat_abi_dims(ctypes.byref(dims))
    actual_dims = (
        int(dims.obs_dim),
        int(dims.move_actions),
        int(dims.verb_actions),
        int(dims.num_species),
        int(dims.num_hazard_kinds),
        int(dims.num_unified_anims),
    )
    expected_dims = (
        OBS_DIM,
        MOVE_ACTIONS,
        VERB_ACTIONS,
        NUM_SPECIES,
        NUM_HAZARD_KINDS,
        NUM_UNIFIED_ANIMS,
    )
    if actual_dims != expected_dims:
        raise RuntimeError(
            f"dst_combat_sim ABI dims mismatch: lib={actual_dims} expected={expected_dims}"
        )
    if obs_hash != int(expected_obs_schema_hash) or eng_fp != int(expected_engine_fingerprint):
        raise RuntimeError(
            f"combat_v2 SHA lock mismatch! "
            f"lib=(obs_schema=0x{obs_hash:016x}, fingerprint=0x{eng_fp:016x}) vs "
            f"expected=(obs_schema=0x{int(expected_obs_schema_hash):016x}, "
            f"fingerprint=0x{int(expected_engine_fingerprint):016x}). "
            "Rebuild dst_combat_sim or sync EXPECTED_OBS_SCHEMA_HASH / EXPECTED_ENGINE_FINGERPRINT."
        )
    return {
        "obs_schema_hash": obs_hash,
        "engine_fingerprint": eng_fp,
        "obs_dim": int(dims.obs_dim),
        "move_actions": int(dims.move_actions),
        "verb_actions": int(dims.verb_actions),
    }


def load_combat_sim_lib(
    lib_path: Optional[Path | str] = None,
    *,
    expected_obs_schema_hash: int = EXPECTED_OBS_SCHEMA_HASH,
    expected_engine_fingerprint: int = EXPECTED_ENGINE_FINGERPRINT,
) -> ctypes.CDLL:
    path = Path(lib_path) if lib_path is not None else default_combat_lib_path()
    path = path.resolve()
    if path in _LIB_CACHE:
        lib = _LIB_CACHE[path]
        _validate_combat_lib(
            lib,
            expected_obs_schema_hash=expected_obs_schema_hash,
            expected_engine_fingerprint=expected_engine_fingerprint,
        )
        return lib
    if not path.is_file():
        raise FileNotFoundError(
            f"Compiled Rust combat simulator library not found at {path}. "
            "Build it with: cargo build --release --manifest-path sim/dst-combat-sim/Cargo.toml"
        )
    lib = ctypes.CDLL(str(path))

    # Schema / ABI lock symbols
    lib.combat_schema_hash.argtypes = []
    lib.combat_schema_hash.restype = ctypes.c_uint64
    lib.combat_engine_fingerprint.argtypes = []
    lib.combat_engine_fingerprint.restype = ctypes.c_uint64
    lib.combat_abi_dims.argtypes = [ctypes.POINTER(CAbiDims)]
    lib.combat_abi_dims.restype = None

    _validate_combat_lib(
        lib,
        expected_obs_schema_hash=expected_obs_schema_hash,
        expected_engine_fingerprint=expected_engine_fingerprint,
    )

    # Pool lifecycle & zero-copy step
    lib.combat_pool_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.combat_pool_create.restype = ctypes.c_void_p

    lib.combat_pool_destroy.argtypes = [ctypes.c_void_p]
    lib.combat_pool_destroy.restype = None

    lib.combat_pool_reset.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.combat_pool_reset.restype = ctypes.c_int32

    lib.combat_pool_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(CStepInfo),
    ]
    lib.combat_pool_step.restype = ctypes.c_int32

    # Optional symbols (scripted baseline & JSON replay export, when present in DLL)
    if hasattr(lib, "combat_pool_set_config"):
        lib.combat_pool_set_config.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.combat_pool_set_config.restype = ctypes.c_int32

    if hasattr(lib, "combat_baseline_act"):
        lib.combat_baseline_act.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.combat_baseline_act.restype = ctypes.c_int32

    if hasattr(lib, "combat_export_replay_json"):
        lib.combat_export_replay_json.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.combat_export_replay_json.restype = ctypes.c_int32

    if hasattr(lib, "combat_scenario_count"):
        lib.combat_scenario_count.argtypes = []
        lib.combat_scenario_count.restype = ctypes.c_uint32

    if hasattr(lib, "combat_scenario_name"):
        lib.combat_scenario_name.argtypes = [ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
        lib.combat_scenario_name.restype = ctypes.c_int32

    if hasattr(lib, "combat_shard_scenario_count"):
        lib.combat_shard_scenario_count.argtypes = [ctypes.c_uint32]
        lib.combat_shard_scenario_count.restype = ctypes.c_uint32

    if hasattr(lib, "combat_shard_scenario_ids"):
        lib.combat_shard_scenario_ids.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        lib.combat_shard_scenario_ids.restype = ctypes.c_int32

    if hasattr(lib, "combat_scenario_shard_mask"):
        lib.combat_scenario_shard_mask.argtypes = [ctypes.c_uint32]
        lib.combat_scenario_shard_mask.restype = ctypes.c_uint32

    _LIB_CACHE[path] = lib
    return lib


def get_shard_scenario_ids(
    shard: str = "all",
    lib_path: Optional[Path | str] = None,
) -> tuple[int, ...]:
    """Return canonical scenario IDs for `shard` (`'all'|'surface'|'caves'`), synced with Rust C-ABI."""
    sh = str(shard or "all").strip().lower()
    if sh in ("all", ""):
        return tuple(range(SCENARIO_COUNT))
    if sh in ("surface", "combat_surface", "shard_surface"):
        shard_idx = 0
        fallback = SHARD_SURFACE_SCENARIO_IDS
    elif sh in ("caves", "combat_caves", "shard_caves"):
        shard_idx = 1
        fallback = SHARD_CAVES_SCENARIO_IDS
    else:
        raise ValueError(f"Unknown shard={shard!r}; expected 'all', 'surface', or 'caves'")

    try:
        lib = load_combat_sim_lib(lib_path)
    except FileNotFoundError:
        return fallback

    if not (hasattr(lib, "combat_shard_scenario_count") and hasattr(lib, "combat_shard_scenario_ids")):
        return fallback

    cnt = int(lib.combat_shard_scenario_count(ctypes.c_uint32(shard_idx)))
    if cnt <= 0:
        return fallback
    buf = (ctypes.c_uint32 * cnt)()
    wrote = int(lib.combat_shard_scenario_ids(ctypes.c_uint32(shard_idx), buf, ctypes.c_size_t(cnt)))
    if wrote != cnt:
        raise RuntimeError(f"combat_shard_scenario_ids({shard_idx}) wrote {wrote} != {cnt}")
    ids = tuple(int(buf[i]) for i in range(cnt))
    if ids != fallback:
        raise RuntimeError(f"Shard {sh!r} scenario IDs diverged from Rust C-ABI: py={fallback} rust={ids}")
    return ids


def get_scenario_names(lib_path: Optional[Path | str] = None) -> dict[int, str]:
    """Query all scenario ID -> canonical name mappings from the compiled Rust DLL."""
    lib = load_combat_sim_lib(lib_path)
    if not (hasattr(lib, "combat_scenario_count") and hasattr(lib, "combat_scenario_name")):
        return {}
    cnt = int(lib.combat_scenario_count())
    buf = ctypes.create_string_buffer(256)
    out: dict[int, str] = {}
    for sid in range(cnt):
        n = int(lib.combat_scenario_name(ctypes.c_uint32(sid), buf, ctypes.c_size_t(len(buf))))
        if n > 0:
            out[sid] = buf.raw[:n].decode("utf-8", errors="replace")
    return out


# ---------------------------------------------------------------------------
# Vectorized Combat Environment Wrapper
# ---------------------------------------------------------------------------


class CombatVecEnv:
    """High-throughput zero-copy vectorized Rust general combat simulator (`combat_v2`)."""

    def __init__(
        self,
        num_envs: int,
        num_threads: int = 8,
        config: Optional[CombatSimConfig] = None,
        arena_bank_bytes: Optional[bytes] = None,
        arena_bank_path: Optional[Path | str] = None,
        lib_path: Optional[Path | str] = None,
        verify_arena_sha256: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._handle = None
        self.num_envs = _validate_int_range("num_envs", num_envs, 1, MAX_VEC_ENVS)
        self.num_threads = _validate_int_range("num_threads", num_threads, 0, MAX_VEC_ENVS)
        self.config = config if config is not None else CombatSimConfig()
        self.lib = load_combat_sim_lib(lib_path)

        if arena_bank_bytes is None:
            cand_path = Path(arena_bank_path) if arena_bank_path is not None else default_arena_bank_path(self.config.split)
            if cand_path.is_file():
                arena_bank_bytes = load_arena_bank_bytes(
                    split=self.config.split,
                    path=cand_path,
                    verify_sha256=verify_arena_sha256,
                )
            else:
                arena_bank_bytes = b""

        cfg_bytes = self.config.to_json_bytes()
        arena_ptr = arena_bank_bytes if len(arena_bank_bytes) > 0 else None
        self._handle = self.lib.combat_pool_create(
            cfg_bytes,
            ctypes.c_size_t(len(cfg_bytes)),
            arena_ptr,
            ctypes.c_size_t(len(arena_bank_bytes)),
            ctypes.c_size_t(self.num_envs),
            ctypes.c_size_t(self.num_threads),
        )
        if not self._handle:
            raise RuntimeError(
                f"combat_pool_create failed for num_envs={self.num_envs}, config={self.config}"
            )

        # Pre-allocated 32-byte-aligned fixed buffers (zero per-step allocations)
        self._pinned_storage: list[object] = []

        def alloc(ctype, shape: tuple[int, ...], dtype) -> tuple[ctypes.Array, np.ndarray]:
            backing, mv, raw, view = _alloc_fixed_buffer(ctype, shape, dtype)
            self._pinned_storage.append((backing, mv))
            return raw, view

        self._obs_raw, self._obs_view = alloc(ctypes.c_float, (self.num_envs, OBS_DIM), np.float32)
        self._mm_raw, self._mm_view = alloc(ctypes.c_uint8, (self.num_envs, MOVE_ACTIONS), np.uint8)
        self._vm_raw, self._vm_view = alloc(ctypes.c_uint8, (self.num_envs, VERB_ACTIONS), np.uint8)
        self._rew_raw, self._rew_view = alloc(ctypes.c_float, (self.num_envs,), np.float32)
        self._done_raw, self._done_view = alloc(ctypes.c_uint8, (self.num_envs,), np.uint8)
        self._seeds_raw, self._seeds_buf = alloc(ctypes.c_uint64, (self.num_envs,), np.uint64)
        self._move_in_raw, self._move_in = alloc(ctypes.c_uint8, (self.num_envs,), np.uint8)
        self._verb_in_raw, self._verb_in = alloc(ctypes.c_uint8, (self.num_envs,), np.uint8)
        self._info_buf = (CStepInfo * self.num_envs)()
        self._info_np = np.ctypeslib.as_array(self._info_buf)

    def _fresh_view(self, raw: ctypes.Array, shape: tuple[int, ...], dtype) -> np.ndarray:
        return np.frombuffer(raw, dtype=dtype).reshape(shape)

    @property
    def obs(self) -> np.ndarray:
        return self._fresh_view(self._obs_raw, (self.num_envs, OBS_DIM), np.float32)

    @property
    def move_mask(self) -> np.ndarray:
        return self._fresh_view(self._mm_raw, (self.num_envs, MOVE_ACTIONS), np.uint8)

    @property
    def verb_mask(self) -> np.ndarray:
        return self._fresh_view(self._vm_raw, (self.num_envs, VERB_ACTIONS), np.uint8)

    @property
    def rewards(self) -> np.ndarray:
        return self._fresh_view(self._rew_raw, (self.num_envs,), np.float32)

    @property
    def dones(self) -> np.ndarray:
        return self._fresh_view(self._done_raw, (self.num_envs,), np.uint8)

    def step_info_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Zero-copy cumulative episode counters `(hits_taken[N], kills[N], armor_lost[N])` from last step.

        Note: Rust writes `step_info()` BEFORE `auto_reset`, so terminal steps hold final episode totals.
        """
        return (
            self._info_np["hits_taken"].astype(np.int32, copy=True),
            self._info_np["kills"].astype(np.int32, copy=True),
            self._info_np["armor_lost"].astype(np.float32, copy=True),
        )

    def set_config(self, config: CombatSimConfig) -> None:
        """Hot-update curriculum stage / scenario weights on the active pool if supported by DLL."""
        with self._lock:
            if not self._handle:
                raise RuntimeError("CombatVecEnv is closed")
            self.config = config
            if not hasattr(self.lib, "combat_pool_set_config"):
                return
            cfg_bytes = config.to_json_bytes()
            rc = self.lib.combat_pool_set_config(
                self._handle,
                cfg_bytes,
                ctypes.c_size_t(len(cfg_bytes)),
            )
            if rc != 0:
                raise RuntimeError(f"combat_pool_set_config failed: rc={rc}")

    def reset(self, seeds: Sequence[int] | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(seeds, dtype=np.uint64)
        if arr.shape != (self.num_envs,):
            raise ValueError(f"Expected {self.num_envs} seeds, got shape {arr.shape}")
        with self._lock:
            if not self._handle:
                raise RuntimeError("CombatVecEnv is closed")
            np.copyto(self._seeds_buf, arr)
            rc = self.lib.combat_pool_reset(
                self._handle,
                self._seeds_raw,
                self._obs_raw,
                self._mm_raw,
                self._vm_raw,
            )
            if rc != 0:
                raise RuntimeError(f"combat_pool_reset failed: rc={rc}")
            return self.obs, self.move_mask, self.verb_mask

    def step(
        self,
        moves: np.ndarray | Sequence[int],
        verbs: np.ndarray | Sequence[int],
        collect_infos: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        m_arr = np.asarray(moves, dtype=np.uint8)
        v_arr = np.asarray(verbs, dtype=np.uint8)
        if m_arr.shape != (self.num_envs,) or v_arr.shape != (self.num_envs,):
            raise ValueError(
                f"Action shapes must be ({self.num_envs},), got {m_arr.shape}, {v_arr.shape}"
            )
        with self._lock:
            if not self._handle:
                raise RuntimeError("CombatVecEnv is closed")
            np.copyto(self._move_in, m_arr)
            np.copyto(self._verb_in, v_arr)

            info_ptr = self._info_buf if collect_infos else ctypes.POINTER(CStepInfo)()
            rc = self.lib.combat_pool_step(
                self._handle,
                self._move_in_raw,
                self._verb_in_raw,
                self._obs_raw,
                self._mm_raw,
                self._vm_raw,
                self._rew_raw,
                self._done_raw,
                info_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"combat_pool_step failed: rc={rc}")

            finished_infos: list[dict[str, Any]] = []
            if collect_infos and np.any(self._done_view):
                for idx in np.nonzero(self._done_view)[0]:
                    i = int(idx)
                    finished_infos.append(step_info_to_dict(self._info_buf[i], env_idx=i))

            return (
                self.obs,
                self.move_mask,
                self.verb_mask,
                self.rewards,
                self.dones,
                finished_infos,
            )

    def baseline_act(self) -> tuple[np.ndarray, np.ndarray]:
        """Query the compiled Rust scripted baseline for all envs in the pool (when exported)."""
        with self._lock:
            if not self._handle:
                raise RuntimeError("CombatVecEnv is closed")
            if not hasattr(self.lib, "combat_baseline_act"):
                raise NotImplementedError("dst_combat_sim DLL does not export combat_baseline_act")
            moves = np.zeros((self.num_envs,), dtype=np.uint8)
            verbs = np.zeros((self.num_envs,), dtype=np.uint8)
            rc = self.lib.combat_baseline_act(
                self._handle,
                moves.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                verbs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            if rc != 0:
                raise RuntimeError(f"combat_baseline_act failed: rc={rc}")
            return moves, verbs

    def scenario_count(self) -> int:
        if not hasattr(self.lib, "combat_scenario_count"):
            return 0
        return int(self.lib.combat_scenario_count())

    def scenario_name(self, scenario_id: int) -> str:
        if not hasattr(self.lib, "combat_scenario_name"):
            return str(scenario_id)
        buf = ctypes.create_string_buffer(256)
        n = int(self.lib.combat_scenario_name(ctypes.c_uint32(int(scenario_id)), buf, ctypes.c_size_t(len(buf))))
        return buf.raw[:n].decode("utf-8", errors="replace") if n > 0 else str(scenario_id)

    def export_replay_json(self, env_idx: int, out_path: Path | str) -> None:
        """Export an episode replay JSON compatible with `sim/combat_viewer/index.html`."""
        idx = _validate_int_range("env_idx", env_idx, 0, self.num_envs - 1, exc_cls=IndexError)
        with self._lock:
            if not self._handle:
                raise RuntimeError("CombatVecEnv is closed")
            if not hasattr(self.lib, "combat_export_replay_json"):
                raise NotImplementedError("dst_combat_sim DLL does not export combat_export_replay_json")
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            bp = str(p).encode("utf-8")
            rc = self.lib.combat_export_replay_json(
                self._handle,
                ctypes.c_size_t(idx),
                bp,
                ctypes.c_size_t(len(bp)),
            )
            if rc != 0:
                raise RuntimeError(f"combat_export_replay_json({out_path}) failed: rc={rc}")

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            handle = getattr(self, "_handle", None)
            if handle:
                self._handle = None
                self.lib.combat_pool_destroy(handle)

    def __copy__(self):
        raise TypeError("CombatVecEnv owns a native handle and cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError("CombatVecEnv owns a native handle and cannot be copied")

    def __reduce__(self):
        raise TypeError("CombatVecEnv owns a native handle and cannot be pickled")

    def __enter__(self) -> "CombatVecEnv":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
