"""Checked C ABI and multi-scenario batches. No torch import required.

Optional bindings assume a NUL-terminated UTF-8 JSON object for
dst_pool_create_with_config, the same (u32, u32, u64) arguments as
dst_pool_create for dst_pool_create_real_lua, and an out-parameter plus i32
status for dst_pool_priv_spec. These extensions are independent of the eight
locked exports. An explicit real-Lua request must never run a synthetic pool.
"""

from __future__ import annotations

import ctypes as ct
import json
import math
import os
import sys
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import ARG_SLICES, IDS, MASKS, OBS, OBS_SPEC, PRIV_OBS, SCHEMA_VERSION
from .replay_io import export_episode_telemetry as export_episode_telemetry

MAX_POOL_ENVS = 4096
EXPECTED_OBS_SPEC_SIZE = 52
EXPECTED_ACTION_SIZE = 4
MAX_SEED = (1 << 64) - 1


class NativeAction(ct.Structure):
    _fields_ = [(name, ct.c_uint8) for name in ("move_dir", "verb", "arg1", "arg2")]


class DstPoolObsSpec(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in (
        "schema_version", "move_actions", "verb_actions", "self_dim",
        "max_inv_slots", "inv_feat_dim", "max_ent_slots", "ent_feat_dim",
        "max_rec_slots", "rec_feat_dim", "flat_obs_dim", "flat_id_dim", "flat_mask_dim",
    )]

    def as_tuple(self) -> tuple[int, ...]:
        return tuple(getattr(self, name) for name, _ in self._fields_)


class DstPoolPrivSpec(ct.Structure):
    """Optional additive descriptor, independent of the locked 52-byte ABI."""
    _fields_ = [(name, ct.c_uint32) for name in (
        "schema_version", "global_dim", "max_ent_slots", "ent_feat_dim", "flat_priv_dim",
    )]


def _integer(name: str, value: int, lo: int, hi: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not lo <= value <= hi:
        raise ValueError(f"{name}={value} outside [{lo}, {hi}]")
    return value


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    scenario_id: int
    name: str
    shard: str
    combat: bool

    def __post_init__(self):
        _integer("scenario_id", self.scenario_id, 0, 2**32 - 1)
        if self.shard not in ("overworld", "caves") or not isinstance(self.name, str) or not self.name:
            raise ValueError("scenario requires a name and an overworld or caves shard")
        if not isinstance(self.combat, bool):
            raise TypeError("combat must be a bool")


SCENARIOS = (
    ScenarioSpec(0, "overworld_survival", "overworld", False),
    ScenarioSpec(1, "spider_combat", "overworld", True),
    ScenarioSpec(2, "caves_survival", "caves", False),
    ScenarioSpec(3, "ancient_guardian", "caves", True),
)

OVERWORLD_STAGE_A = (
    "ow_s1_spider_zero_hit",
    "ow_s1_spider_warrior",
    "ow_s1_spider_den_t1",
    "ow_s1_tallbird",
    "ow_s1_beefalo",
    "ow_s1_hound_types",
    "ow_s1_pig_werepig",
    "ow_s1_merm_swamp",
    "ow_s1_tentacle_solo",
    "ow_s1_clockwork_single",
    "ow_s1_shadow_surface",
    "ow_s1_marotter",
    "ow_s1_catcoon_frog_bee",
    "ow_s1_voltgoat",
)

OVERWORLD_STAGE_B = (
    "ow_s2_spider_pack_den",
    "ow_s2_spider_den_t2",
    "ow_s2_spider_den_t3",
    "ow_s2_beefalo_herd_split",
    "ow_s2_hounds_with_pigs",
    "ow_s2_clockwork_pair",
    "ow_s2_clockwork_trio_hambat",
    "ow_s2_swamp_tentacle_hazard",
    "ow_s2_marotter_coast_pair",
    "ow_s2_killerbee_frog_group",
    "ow_s2_shadow_pair",
    "ow_s2_midfight_gear_light",
    "ow_s2_stand_ground",
    "ow_s2_evade_overwhelmed",
    "ow_s2_forage_scavenge",
)

OVERWORLD_SCENARIOS = OVERWORLD_STAGE_A + OVERWORLD_STAGE_B

CAVES_STAGE_A = (
    "cv_s1_cave_spiders",
    "cv_s1_bat_group",
    "cv_s1_slurtle_snurtle",
    "cv_s1_bunnyman_solo",
    "cv_s1_mushgnome",
    "cv_s1_molebat",
    "cv_s1_worm_single",
    "cv_s1_slurper",
    "cv_s1_shadow_monkey_single",
    "cv_s1_shadow_nightmare",
    "cv_s1_ruins_clockwork_single",
)

CAVES_STAGE_B = (
    "cv_s2_cave_spider_corridor",
    "cv_s2_dropperweb_avoid",
    "cv_s2_bunnyman_meat_avoid",
    "cv_s2_depthworm_wave",
    "cv_s2_ruins_clockwork_pair",
    "cv_s2_slurper_shadow",
    "cv_s2_shadow_pair",
    "cv_s2_dark_light_stress",
    "cv_s2_stand_ground_caves",
    "cv_s2_evade_ruins_disaster",
    "cv_s2_forage_caves",
)

CAVES_SCENARIOS = CAVES_STAGE_A + CAVES_STAGE_B

ALL_REAL_LUA_SCENARIOS = tuple(s.name for s in SCENARIOS) + OVERWORLD_SCENARIOS + CAVES_SCENARIOS

SURVIVAL_SCENARIOS = frozenset({
    "overworld_survival", "caves_survival",
})


def stage_scenarios(shard: str, stage: str) -> tuple[str, ...]:
    if shard not in ("overworld", "caves", "all"):
        raise ValueError(f"unknown shard {shard!r}")
    if stage not in ("stage_a", "stage_b", "full"):
        raise ValueError(f"unknown curriculum stage {stage!r}")
    ow = {"stage_a": OVERWORLD_STAGE_A, "stage_b": OVERWORLD_STAGE_B, "full": OVERWORLD_SCENARIOS}[stage]
    cv = {"stage_a": CAVES_STAGE_A, "stage_b": CAVES_STAGE_B, "full": CAVES_SCENARIOS}[stage]
    if shard == "overworld":
        return ow
    if shard == "caves":
        return cv
    return ow + cv


def scenario_shard(name: str) -> str | None:
    if not isinstance(name, str) or not name:
        raise ValueError(f"invalid scenario name {name!r}")
    if name.startswith("cv_") or name in ("caves_survival", "ancient_guardian"):
        return "caves"
    if name.startswith("ow_") or name in ("overworld_survival", "spider_combat"):
        return "overworld"
    return None


def scenarios_for_shard(shard: str) -> tuple[ScenarioSpec, ...]:
    if shard not in ("overworld", "caves", "all"):
        raise ValueError(f"unknown shard {shard!r}")
    return tuple(s for s in SCENARIOS if shard in ("all", s.shard))


def _resolve_pool_spec(scenario: int | ScenarioSpec, real_lua: bool,
                       options: Mapping[str, Any] | None) -> ScenarioSpec:
    base = scenario if isinstance(scenario, ScenarioSpec) else SCENARIOS[scenario]
    opt_shard = options.get("shard") if options else None
    opt_mix = options.get("scenario_mix") if options else None
    if not real_lua and (opt_shard is not None or opt_mix is not None):
        raise ValueError("shard and scenario_mix pool options require real_lua=True")
    if opt_shard is not None and opt_shard not in ("overworld", "caves"):
        raise ValueError("pool shard must be overworld or caves")
    mix_names: tuple[str, ...] = ()
    required: set[str] = set()
    if opt_mix is not None:
        if isinstance(opt_mix, (str, bytes)) or not isinstance(opt_mix, Sequence) or not (1 <= len(opt_mix) <= 256):
            raise ValueError("scenario_mix must be a sequence of 1..=256 scenario names")
        mix_names = tuple(opt_mix)
        required = {s for name in mix_names if (s := scenario_shard(name)) is not None}
        if len(required) > 1:
            raise ValueError("single native pool scenario_mix cannot span both overworld and caves")
        if opt_shard is not None and required and required != {opt_shard}:
            raise ValueError(f"scenario_mix conflicts with pool shard {opt_shard!r}")
    inferred = opt_shard or (next(iter(required)) if required else None)
    if isinstance(scenario, ScenarioSpec):
        abi_shard = (
            SCENARIOS[scenario.scenario_id].shard
            if scenario.scenario_id < len(SCENARIOS)
            else scenario.shard
        )
        effective = inferred or abi_shard
        if scenario.shard != effective:
            raise ValueError(
                f"scenario {scenario.name!r} ({scenario.shard}) conflicts with effective native shard {effective!r}"
            )
        return scenario
    if not real_lua:
        return base
    resolved_shard = inferred or base.shard
    if resolved_shard != base.shard:
        base = scenarios_for_shard(resolved_shard)[0]
    if mix_names:
        unique = tuple(dict.fromkeys(mix_names))
        if len(unique) == 1:
            name = unique[0]
            return replace(base, name=name, combat=name not in SURVIVAL_SCENARIOS)
        return replace(base, name=f"{resolved_shard}_mix",
                       combat=any(name not in SURVIVAL_SCENARIOS for name in unique))
    if opt_shard is not None:
        return replace(base, name=f"{resolved_shard}_mix", combat=True)
    return base


@dataclass(frozen=True, slots=True)
class PoolConfig:
    num_envs: int
    scenario: int | ScenarioSpec = 1
    seed: int = 42
    real_lua: bool = False
    options: Mapping[str, Any] | None = None

    def __post_init__(self):
        _integer("num_envs", self.num_envs, 1, MAX_POOL_ENVS)
        _integer("seed", self.seed, 0, MAX_SEED)
        if not isinstance(self.scenario, ScenarioSpec):
            _integer("scenario", self.scenario, 0, len(SCENARIOS) - 1)
        if not isinstance(self.real_lua, bool):
            raise TypeError("real_lua must be a bool")
        if self.options is not None and not isinstance(self.options, Mapping):
            raise TypeError("pool options must be a JSON object")
        if self.options and {"num_envs", "scenario", "seed", "real_lua"}.intersection(self.options):
            raise ValueError("pool options must not override constructor fields")
        if self.options is not None:
            copied = dict(self.options)
            if isinstance(copied.get("scenario_mix"), Sequence) and not isinstance(
                copied.get("scenario_mix"), (str, bytes)
            ):
                copied["scenario_mix"] = list(copied["scenario_mix"])
            object.__setattr__(self, "options", copied)
        _resolve_pool_spec(self.scenario, self.real_lua, self.options)

    @property
    def spec(self) -> ScenarioSpec:
        return _resolve_pool_spec(self.scenario, self.real_lua, self.options)


def library_path(override: str | Path | None = None) -> Path:
    if override is None:
        override = os.environ.get("DST_RL_LIB")
    if override is not None:
        path = Path(override).expanduser().resolve()
    else:
        release = Path(__file__).resolve().parents[1] / "dst-rust-sim" / "target" / "release"
        filename = {"darwin": "libdst_rl.dylib", "win32": "dst_rl.dll"}.get(sys.platform, "libdst_rl.so")
        path = release / filename
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run cargo build --release --offline -p dst-rl in sim/dst-rust-sim")
    return path


def _bind(lib: ct.CDLL) -> None:
    handle = ct.c_void_p
    byte, floats = ct.POINTER(ct.c_uint8), ct.POINTER(ct.c_float)
    create_args = [ct.c_uint32, ct.c_uint32, ct.c_uint64]
    signatures = {
        "dst_pool_obs_spec": ([ct.POINTER(DstPoolObsSpec)], ct.c_int32),
        "dst_pool_create": (create_args, handle),
        "dst_pool_reset": ([handle, byte, ct.POINTER(ct.c_uint64)], ct.c_int32),
        "dst_pool_step": ([handle, ct.POINTER(NativeAction), floats, byte], ct.c_int32),
        "dst_pool_obs_ptr": ([handle], floats),
        "dst_pool_id_ptr": ([handle], ct.POINTER(ct.c_uint32)),
        "dst_pool_mask_ptr": ([handle], byte),
        "dst_pool_destroy": ([handle], None),
    }
    optional = {
        "dst_pool_create_with_config": ([ct.c_char_p], handle),
        "dst_pool_create_real_lua": (create_args, handle),
        "dst_pool_priv_spec": ([ct.POINTER(DstPoolPrivSpec)], ct.c_int32),
        "dst_pool_outcomes_ptr": ([handle], ct.c_void_p),
        "dst_pool_step_damage_ptr": ([handle], floats),
        "dst_pool_priv_ptr": ([handle], floats),
    }
    for name, signature in optional.items():
        if getattr(lib, name, None) is not None:
            signatures[name] = signature
    for name, (args, result) in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result


def check_abi(lib: ct.CDLL) -> DstPoolObsSpec:
    for typ, size, alignment in ((DstPoolObsSpec, EXPECTED_OBS_SPEC_SIZE, 4),
                                 (NativeAction, EXPECTED_ACTION_SIZE, 1)):
        if (ct.sizeof(typ), ct.alignment(typ)) != (size, alignment):
            raise RuntimeError(f"{typ.__name__} ABI size/alignment mismatch")
    spec = DstPoolObsSpec()
    if lib.dst_pool_obs_spec(ct.byref(spec)) != 0:
        raise RuntimeError("dst_pool_obs_spec failed")
    for (field, _), expected in zip(spec._fields_, OBS_SPEC, strict=True):
        if getattr(spec, field) != expected:
            raise RuntimeError(f"{SCHEMA_VERSION} ABI mismatch on {field}: got {getattr(spec, field)}, expected {expected}")
    return spec


def _create(lib: ct.CDLL, config: PoolConfig) -> int:
    n, scenario, seed = config.num_envs, config.spec.scenario_id, config.seed
    if config.options or (config.real_lua and hasattr(lib, "dst_pool_create_with_config")):
        if not hasattr(lib, "dst_pool_create_with_config"):
            raise RuntimeError("pool options require dst_pool_create_with_config")
        cfg = dict(config.options or {}, num_envs=n, scenario=scenario, seed=seed, real_lua=config.real_lua)
        ptr = lib.dst_pool_create_with_config(json.dumps(cfg, allow_nan=False).encode())
    elif config.real_lua:
        if not hasattr(lib, "dst_pool_create_real_lua"):
            raise RuntimeError("real Lua requested but this libdst_rl lacks the real-Lua constructors")
        ptr = lib.dst_pool_create_real_lua(n, scenario, seed)
    else:
        ptr = lib.dst_pool_create(n, scenario, seed)
    if not ptr:
        raise RuntimeError(f"native pool creation returned NULL for num_envs={n}, scenario={scenario}")
    return ptr


class _NonCopyable:
    __slots__ = ()

    def __copy__(self):
        raise TypeError("native pool handles cannot be copied or pickled")

    def __deepcopy__(self, memo):
        raise TypeError("native pool handles cannot be copied or pickled")

    def __reduce__(self):
        raise TypeError("native pool handles cannot be copied or pickled")

    def __reduce_ex__(self, protocol):
        raise TypeError("native pool handles cannot be copied or pickled")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _Owner(_NonCopyable):
    """Borrowed ndarray slices retain this owner, even if the pool is closed."""
    __slots__ = ("lib", "ptr")

    def __init__(self, lib, ptr):
        self.lib, self.ptr = lib, ptr

    def __del__(self):
        ptr, self.ptr = self.ptr, None
        if ptr:
            self.lib.dst_pool_destroy(ptr)

    def view(self, ptr, n: int, width: int, dtype) -> np.ndarray:
        address = ct.cast(ptr, ct.c_void_p).value
        if not address or address % np.dtype(dtype).alignment:
            raise RuntimeError("pool buffer pointer NULL or misaligned")
        raw = (ct.c_uint8 * (n * width * np.dtype(dtype).itemsize)).from_address(address)
        raw.owner = self
        return np.frombuffer(memoryview(raw).toreadonly(), dtype=dtype).reshape(n, width)

    def privileged(self, n: int) -> np.ndarray | None:
        if not (hasattr(self.lib, "dst_pool_priv_spec") and hasattr(self.lib, "dst_pool_priv_ptr")):
            return None
        ptr = self.lib.dst_pool_priv_ptr(self.ptr)
        if not ptr:
            return None
        spec = DstPoolPrivSpec()
        if self.lib.dst_pool_priv_spec(ct.byref(spec)) != 0 or (
            spec.schema_version, spec.global_dim, spec.max_ent_slots, spec.ent_feat_dim, spec.flat_priv_dim
        ) != (1, 16, 32, 16, PRIV_OBS):
            raise RuntimeError("privileged observation ABI mismatch")
        return self.view(ptr, n, PRIV_OBS, np.float32)


def _buffer(name: str, arr: np.ndarray, shape: tuple[int, ...], dtype) -> np.ndarray:
    if not isinstance(arr, np.ndarray) or arr.dtype != dtype:
        raise TypeError(f"{name} must be a numpy.ndarray with dtype={np.dtype(dtype)}")
    if arr.shape != shape:
        raise ValueError(f"{name} shape must be {shape}, got {arr.shape}")
    arr = np.ascontiguousarray(arr)
    if not arr.flags.c_contiguous or arr.nbytes != math.prod(shape) * arr.itemsize or not arr.flags.aligned:
        raise ValueError(f"{name} must be contiguous, correctly sized, and aligned")
    return arr


def validate_masks(masks: np.ndarray) -> None:
    """Independent audit of the packed hierarchy, including unused pair diagonals."""
    m = _buffer("masks", masks, (len(masks), MASKS), np.uint8)
    if (m > 1).any() or not m[:, [0, 9]].all():
        raise ValueError("non-binary masks or missing STOP/NONE")
    for verb, sl in enumerate(ARG_SLICES, 1):
        if not np.array_equal(m[:, 9 + verb], m[:, sl].any(axis=1)):
            raise ValueError(f"verb {verb} disagrees with its submask")
    if m[:, ARG_SLICES[5]].reshape(-1, 32, 32).diagonal(axis1=1, axis2=2).any():
        raise ValueError("INV_APPLY_INV enabled a self pair")


def validate_actions(actions: np.ndarray, masks: np.ndarray) -> None:
    """Validate the entire batch before mutating the first component pool."""
    a = _buffer("actions_u8", actions, (len(masks), 4), np.uint8).astype(np.intp)
    move, verb, src, dst = a.T
    if (move >= 9).any() or (verb >= 9).any() or (src >= 32).any() or (dst >= 32).any():
        raise ValueError("action out of range")
    row = np.arange(len(a))
    pair = (verb == 6) | (verb == 7)
    if ((verb == 0) & (src != 0) | (~pair & (dst != 0)) | ((verb == 8) & (src >= 24))).any():
        raise ValueError("invalid slot or nonzero unused argument")
    offsets = np.array([9] + [s.start for s in ARG_SLICES])[verb]
    offset = offsets + np.where(pair, src * 32 + dst, src)
    if not (masks[row, move] & masks[row, 9 + verb] & masks[row, offset]).all():
        raise ValueError("action violates legal mask")


class DstNativePool(_NonCopyable):
    """Single ABI owner. Default step/reset return stable snapshots per §7.1.

    `views`, `outcomes`, `priv_obs` and `copy=False` borrow live, read-only native data.
    For step(copy=False), reward and done arrays are reusable output buffers.
    Consume before the next step/reset. Never read borrowed data concurrently
    with a native write. The handle stays alive until the last borrow expires.
    """
    __slots__ = ("_owner", "_config", "_views", "_priv", "_outcomes", "_step_damage", "_rewards", "_dones", "_lock")
    OVERWORLD_SURVIVAL, SPIDER_COMBAT, CAVES_SURVIVAL, ANCIENT_GUARDIAN = range(4)

    def __init__(self, lib_path: str | Path | None = None, num_envs: int = 1,
                 scenario: int | ScenarioSpec = SPIDER_COMBAT, seed: int = 42, *,
                 real_lua: bool = False, options: Mapping[str, Any] | None = None):
        if hasattr(self, "_lock"):
            raise RuntimeError("cannot reinitialize a native pool")
        config = PoolConfig(num_envs, scenario, seed, real_lua, options)
        lib = ct.CDLL(str(library_path(lib_path)))
        _bind(lib)
        check_abi(lib)
        owner = _Owner(lib, _create(lib, config))
        n = config.num_envs
        views = (
            owner.view(lib.dst_pool_obs_ptr(owner.ptr), n, OBS, np.float32),
            owner.view(lib.dst_pool_id_ptr(owner.ptr), n, IDS, np.uint32),
            owner.view(lib.dst_pool_mask_ptr(owner.ptr), n, MASKS, np.uint8),
        )
        object.__setattr__(self, "_lock", threading.RLock())
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "_config", config)
        object.__setattr__(self, "_views", views)
        object.__setattr__(self, "_priv", owner.privileged(n))
        outcomes_ptr = getattr(lib, "dst_pool_outcomes_ptr", None)
        ptr = outcomes_ptr(owner.ptr) if outcomes_ptr is not None else None
        if config.real_lua and not ptr:
            raise RuntimeError(
                "real_lua pool requires dst_pool_outcomes_ptr in libdst_rl; "
                "rebuild sim/dst-rust-sim release library"
            )
        object.__setattr__(self, "_outcomes", owner.view(ptr, n, 1, np.uint8).reshape(n) if ptr else None)
        dmg_ptr = getattr(lib, "dst_pool_step_damage_ptr", None)
        dptr = dmg_ptr(owner.ptr) if dmg_ptr is not None else None
        if not dptr:
            raise RuntimeError(
                "libdst_rl missing dst_pool_step_damage_ptr; "
                "rebuild sim/dst-rust-sim release library"
            )
        object.__setattr__(self, "_step_damage", owner.view(dptr, n, 1, np.float32).reshape(n))
        object.__setattr__(self, "_rewards", np.empty(n, dtype=np.float32))
        object.__setattr__(self, "_dones", np.empty(n, dtype=np.uint8))

    @classmethod
    def from_config(cls, config: PoolConfig, lib_path=None):
        return cls(lib_path, config.num_envs, config.scenario, config.seed,
                   real_lua=config.real_lua, options=config.options)

    def __setattr__(self, name, value):
        raise AttributeError(f"DstNativePool attributes are immutable (cannot set {name!r})")

    def __delattr__(self, name):
        raise AttributeError(f"DstNativePool attributes are immutable (cannot delete {name!r})")

    @property
    def num_envs(self) -> int:
        return self._config.num_envs

    @property
    def scenario(self) -> int:
        return self._config.spec.scenario_id

    @property
    def scenarios(self) -> tuple[ScenarioSpec, ...]:
        return (self._config.spec,) * self.num_envs

    @property
    def spec(self) -> DstPoolObsSpec:
        return DstPoolObsSpec(*OBS_SPEC)

    def _require_open(self) -> _Owner:
        if self._owner is None:
            raise RuntimeError("DstNativePool handle is closed")
        return self._owner

    @property
    def views(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with self._lock:
            self._require_open()
            return self._views

    @property
    def priv_obs(self) -> np.ndarray | None:
        with self._lock:
            self._require_open()
            return self._priv

    @property
    def outcomes(self) -> np.ndarray | None:
        with self._lock:
            self._require_open()
            return self._outcomes

    @property
    def step_damage(self) -> np.ndarray | None:
        with self._lock:
            self._require_open()
            return self._step_damage

    @property
    def ticks_per_step(self) -> int:
        ticks = (self._config.options or {}).get("ticks_per_step")
        return 2 if ticks is None else int(ticks)

    def reset(self, env_mask: np.ndarray | None = None, seeds: np.ndarray | None = None, *, copy=True):
        with self._lock:
            owner = self._require_open()
            mask = None if env_mask is None else _buffer("env_mask", env_mask, (self.num_envs,), np.uint8)
            seeds = None if seeds is None else _buffer("seeds", seeds, (self.num_envs,), np.uint64)
            rc = owner.lib.dst_pool_reset(
                owner.ptr,
                None if mask is None else mask.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                None if seeds is None else seeds.ctypes.data_as(ct.POINTER(ct.c_uint64)),
            )
            if rc:
                raise RuntimeError(f"dst_pool_reset failed with code {rc}")
            return tuple(x.copy() for x in self._views) if copy else self._views

    def step(self, actions_u8: np.ndarray, *, copy=True):
        with self._lock:
            owner = self._require_open()
            act = _buffer("actions_u8", actions_u8, (self.num_envs, 4), np.uint8)
            rewards = _buffer("rewards", self._rewards, (self.num_envs,), np.float32)
            dones = _buffer("dones", self._dones, (self.num_envs,), np.uint8)
            rc = owner.lib.dst_pool_step(
                owner.ptr, act.ctypes.data_as(ct.POINTER(NativeAction)),
                rewards.ctypes.data_as(ct.POINTER(ct.c_float)), dones.ctypes.data_as(ct.POINTER(ct.c_uint8)),
            )
            if rc:
                raise RuntimeError(f"dst_pool_step failed with code {rc} (check legal masks and unused bytes)")
            result = (*self._views, rewards, dones)
            return tuple(x.copy() for x in result) if copy else result

    def close(self) -> None:
        with self._lock:
            for field in ("_views", "_priv", "_outcomes", "_step_damage", "_owner"):
                object.__setattr__(self, field, None)


class MultiScenarioPool(_NonCopyable):
    """Own one native pool per group. Only the concatenated batch is copied."""

    def __init__(self, pools: Sequence[DstNativePool]):
        if not pools or len(set(pools)) != len(pools):
            raise ValueError("expected one or more distinct native pools")
        self.pools = tuple(pools)
        self.num_envs = sum(p.num_envs for p in pools)
        self.scenarios = tuple(s for p in pools for s in p.scenarios)
        ends = np.cumsum([0] + [p.num_envs for p in pools]).tolist()
        self.slices = tuple(slice(i, j) for i, j in zip(ends, ends[1:]))
        if len({p.priv_obs is None for p in pools}) != 1:
            raise ValueError("all component pools must have the same privileged channel availability")

        available = [p.outcomes is not None for p in pools]
        if any(available) and not all(available):
            raise ValueError("all component pools must have the same outcome availability")
        self._outcomes = np.empty(self.num_envs, np.uint8) if all(available) else None
        dmg_avail = [p.step_damage is not None for p in pools]
        if any(dmg_avail) and not all(dmg_avail):
            raise ValueError("all component pools must have the same step_damage availability")
        self._step_damage = np.empty(self.num_envs, np.float32) if all(dmg_avail) else None
        cadences = {p.ticks_per_step for p in pools}
        if len(cadences) != 1:
            raise ValueError("all component pools must have the same ticks_per_step")
        self.ticks_per_step = next(iter(cadences))
        self._refresh_outcomes()

    @property
    def outcomes(self) -> np.ndarray | None:
        if self._outcomes is None:
            return None
        return np.frombuffer(memoryview(self._outcomes).toreadonly(), dtype=np.uint8)

    @property
    def step_damage(self) -> np.ndarray | None:
        if self._step_damage is None:
            return None
        return np.frombuffer(memoryview(self._step_damage).toreadonly(), dtype=np.float32)

    def _refresh_outcomes(self):
        if self._outcomes is not None:
            for pool, lanes in zip(self.pools, self.slices):
                self._outcomes[lanes] = pool.outcomes
        if self._step_damage is not None:
            for pool, lanes in zip(self.pools, self.slices):
                self._step_damage[lanes] = pool.step_damage

    @classmethod
    def from_configs(cls, configs: Sequence[PoolConfig], lib_path=None):
        pools = []
        try:
            for config in configs:
                pools.append(DstNativePool.from_config(config, lib_path))
            return cls(pools)
        except BaseException:
            for pool in pools:
                pool.close()
            raise

    @classmethod
    def for_shard(cls, shard: str, num_envs: int, seed: int = 42, lib_path=None):
        specs = scenarios_for_shard(shard)
        _integer("num_envs", num_envs, len(specs), MAX_POOL_ENVS)
        _integer("seed", seed, 0, MAX_SEED)
        q, r = divmod(num_envs, len(specs))
        configs = [PoolConfig(q + (i < r), s, (seed + i * num_envs) & MAX_SEED)
                   for i, s in enumerate(specs)]
        return cls.from_configs(configs, lib_path)

    @property
    def spec(self) -> DstPoolObsSpec:
        return self.pools[0].spec

    @property
    def priv_obs(self) -> np.ndarray | None:
        parts = [p.priv_obs for p in self.pools]
        return None if parts[0] is None else np.concatenate(parts)

    def _check_inputs(self, **inputs):
        for pool in self.pools:
            outputs = (*pool.views, pool._rewards, pool._dones, pool.priv_obs,
                       pool.outcomes, self._outcomes, pool.step_damage, self._step_damage)
            for name, array in inputs.items():
                if isinstance(array, np.ndarray) and any(
                        np.shares_memory(array, out) for out in outputs if out is not None):
                    raise ValueError(f"{name} overlaps a component pool output buffer")

    def reset(self, env_mask=None, seeds=None):
        self._check_inputs(env_mask=env_mask, seeds=seeds)
        if env_mask is not None:
            env_mask = _buffer("env_mask", env_mask, (self.num_envs,), np.uint8)
        if seeds is not None:
            seeds = _buffer("seeds", seeds, (self.num_envs,), np.uint64)
        if env_mask is not None and (env_mask > 1).any():
            raise ValueError("env_mask must be binary (0 or 1)")
        parts = [p.reset(None if env_mask is None else env_mask[s], None if seeds is None else seeds[s],
                         copy=False) for p, s in zip(self.pools, self.slices)]
        self._refresh_outcomes()
        return tuple(np.concatenate(arrays) for arrays in zip(*parts))

    def step(self, actions_u8):
        self._check_inputs(actions=actions_u8)
        actions = _buffer("actions_u8", actions_u8, (self.num_envs, 4), np.uint8)
        validate_actions(actions, np.concatenate([p.views[2] for p in self.pools]))
        parts = [p.step(actions[s], copy=False) for p, s in zip(self.pools, self.slices)]
        self._refresh_outcomes()
        return tuple(np.concatenate(arrays) for arrays in zip(*parts))

    def close(self):
        for pool in self.pools:
            pool.close()
