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


def is_locked_bank_path(path: Path) -> bool:
    """Return True if a bank path points at a held-out test or sealed directory (case-insensitive)."""
    for candidate in (path, path.resolve()):
        if candidate.stem.lower() == "test" or any(p.lower() == "sealed" for p in candidate.parts):
            return True
    return False


def is_resolved_sealed_path(path: Path) -> bool:
    """Return True only when the symlink-resolved target resides under a 'sealed' directory (case-insensitive)."""
    try:
        return any(p.lower() == "sealed" for p in path.expanduser().resolve().parts)
    except OSError:
        return False


def is_verified_locked_test_bank_bytes(data: bytes, *, resolved_sealed: bool = False) -> bool:
    """Verify from raw artifact bytes whether a bank is a locked test or sealed evaluation bank."""
    if len(data) >= 16 and data[:8] == b"DSTCA001":
        version = int.from_bytes(data[8:12], "little")
        split = int.from_bytes(data[12:16], "little")
        return version == 1 and (split == 2 or (split == 1 and resolved_sealed))
    try:
        parsed = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(parsed, dict) or parsed.get("schema") != "dst_guardian_rooms_v2":
        return False
    json_split = parsed.get("split")
    if json_split == "train":
        return False
    return (
        json_split == "test"
        or (json_split == "val" and (parsed.get("sealed") is True or resolved_sealed))
    )


def is_verified_locked_test_bank(pool_options: Mapping[str, Any] | None, real_lua: bool) -> bool:
    """Verify that evaluation actually targets a real locked test bank, not merely a flag."""
    if not real_lua or not isinstance(pool_options, Mapping) or not pool_options.get("allow_locked_test_eval"):
        return False
    raw_path = pool_options.get("arena_bank_path")
    if not raw_path:
        return False
    path = Path(raw_path).expanduser()
    if not path.is_file():
        return False
    try:
        data = path.read_bytes()
    except OSError:
        return False
    return is_verified_locked_test_bank_bytes(data, resolved_sealed=is_resolved_sealed_path(path))


def check_guardian_bank(path: Path, split: str, *, allow_locked_test: bool = False) -> None:
    """Keep the dedicated worldgen training and validation pools separate."""
    path = path.expanduser()
    if not allow_locked_test and is_locked_bank_path(path):
        raise ValueError("locked test or sealed bank cannot be used for Guardian training/validation")
    try:
        bank = json.loads(path.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"expected a map_model.guardian_arenas JSON bank at {path}") from exc
    allowed_splits = ("val", "test") if (allow_locked_test and split == "val") else (split,)
    if (not isinstance(bank, dict) or bank.get("schema") != "dst_guardian_rooms_v2"
            or bank.get("split") not in allowed_splits
            or (not allow_locked_test and bank.get("sealed") is True)
            or not isinstance(bank.get("rooms"), list)
            or not bank["rooms"]):
        raise ValueError(f"expected a nonempty unsealed Guardian {split} bank at {path}")


def _resolve_pool_spec(scenario: int | ScenarioSpec, real_lua: bool,
                       options: Mapping[str, Any] | None, num_envs: int | None = None) -> ScenarioSpec:
    base = scenario if isinstance(scenario, ScenarioSpec) else SCENARIOS[scenario]
    opt_shard = options.get("shard") if options else None
    opt_mix = options.get("scenario_mix") if options else None
    opt_lanes = options.get("lane_scenarios") if options else None
    if not real_lua and (opt_shard is not None or opt_mix is not None or opt_lanes is not None):
        raise ValueError("shard, scenario_mix, and lane_scenarios pool options require real_lua=True")
    if opt_shard is not None and opt_shard not in ("overworld", "caves"):
        raise ValueError("pool shard must be overworld or caves")
    if opt_mix is not None and opt_lanes is not None:
        raise ValueError("scenario_mix and lane_scenarios are mutually exclusive")
    mix_names: tuple[str, ...] = ()
    required: set[str] = set()
    if opt_lanes is not None:
        if isinstance(opt_lanes, (str, bytes)) or not isinstance(opt_lanes, Sequence) or not opt_lanes:
            raise ValueError("lane_scenarios must be a non-empty sequence of scenario names")
        if num_envs is not None and len(opt_lanes) != num_envs:
            raise ValueError(f"lane_scenarios length ({len(opt_lanes)}) must equal num_envs ({num_envs})")
        mix_names = tuple(opt_lanes)
        required = {s for name in mix_names if (s := scenario_shard(name)) is not None}
        if len(required) > 1:
            raise ValueError("single native pool lane_scenarios cannot span both overworld and caves")
        if opt_shard is not None and required and required != {opt_shard}:
            raise ValueError(f"lane_scenarios conflicts with pool shard {opt_shard!r}")
    elif opt_mix is not None:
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
            for list_key in ("scenario_mix", "lane_scenarios"):
                if isinstance(copied.get(list_key), Sequence) and not isinstance(
                    copied.get(list_key), (str, bytes)
                ):
                    copied[list_key] = list(copied[list_key])
            object.__setattr__(self, "options", copied)
        _resolve_pool_spec(self.scenario, self.real_lua, self.options, self.num_envs)

    @property
    def spec(self) -> ScenarioSpec:
        return _resolve_pool_spec(self.scenario, self.real_lua, self.options, self.num_envs)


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
        "dst_validate_arena_bank": ([ct.c_char_p, ct.c_char_p, ct.c_size_t], ct.c_int32),
        "dst_pool_priv_spec": ([ct.POINTER(DstPoolPrivSpec)], ct.c_int32),
        "dst_pool_outcomes_ptr": ([handle], ct.c_void_p),
        "dst_pool_step_damage_ptr": ([handle], floats),
        "dst_pool_step_charlie_hits_ptr": ([handle], ct.POINTER(ct.c_uint32)),
        "dst_pool_priv_ptr": ([handle], floats),
        "dst_pool_step_masked": ([handle, ct.POINTER(NativeAction), byte, floats, byte], ct.c_int32),
        "dst_pool_step_with_next_seeds": (
            [handle, ct.POINTER(NativeAction), ct.POINTER(ct.c_uint64), floats, byte],
            ct.c_int32,
        ),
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


MAX_CONSTRUCTOR_JSON_BYTES = 65536


def _constructor_json(config: PoolConfig) -> bytes:
    cfg = dict(config.options or {}, num_envs=config.num_envs,
               scenario=config.spec.scenario_id, seed=config.seed, real_lua=config.real_lua)
    return json.dumps(cfg, allow_nan=False).encode()


def validate_arena_bank_native(config: PoolConfig, lib_path: str | Path | None = None) -> None:
    """Validate an arena bank against native Rust rules (including dropperweb layout feasibility)."""
    if not (config.real_lua and config.options and config.options.get("arena_bank_path")):
        return
    lib = ct.CDLL(str(library_path(lib_path)))
    _bind(lib)
    fn = getattr(lib, "dst_validate_arena_bank", None)
    if fn is None:
        raise RuntimeError(
            "real_lua arena_bank_path validation requires dst_validate_arena_bank in libdst_rl; "
            "rebuild sim/dst-rust-sim release library (`cargo build --release -p dst-rl`)"
        )
    payload = _constructor_json(config)
    if len(payload) > MAX_CONSTRUCTOR_JSON_BYTES:
        raise ValueError(f"pool constructor JSON exceeds {MAX_CONSTRUCTOR_JSON_BYTES} bytes")
    err_buf = ct.create_string_buffer(1024)
    rc = fn(payload, err_buf, len(err_buf))
    if rc != 0:
        detail = err_buf.value.decode("utf-8", errors="replace").strip() or "native arena bank validation failed"
        raise ValueError(detail)


def _create(lib: ct.CDLL, config: PoolConfig) -> int:
    n, scenario, seed = config.num_envs, config.spec.scenario_id, config.seed
    if config.options or (config.real_lua and hasattr(lib, "dst_pool_create_with_config")):
        if not hasattr(lib, "dst_pool_create_with_config"):
            raise RuntimeError("pool options require dst_pool_create_with_config")
        ptr = lib.dst_pool_create_with_config(_constructor_json(config))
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
    __slots__ = ("_owner", "_config", "_lane_scenarios", "_views", "_priv", "_outcomes",
                 "_step_damage", "_step_charlie_hits", "_rewards", "_dones", "_lock")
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
        lane_names = (config.options or {}).get("lane_scenarios")
        if lane_names is not None:
            base = config.spec
            lane_specs = tuple(
                replace(base, name=name, combat=name not in SURVIVAL_SCENARIOS)
                for name in lane_names
            )
        else:
            lane_specs = (config.spec,) * n
        object.__setattr__(self, "_lock", threading.RLock())
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "_config", config)
        object.__setattr__(self, "_lane_scenarios", lane_specs)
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
        charlie_ptr = getattr(lib, "dst_pool_step_charlie_hits_ptr", None)
        cptr = charlie_ptr(owner.ptr) if charlie_ptr is not None else None
        object.__setattr__(
            self,
            "_step_charlie_hits",
            owner.view(cptr, n, 1, np.uint32).reshape(n) if cptr else None,
        )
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
        return self._lane_scenarios

    @property
    def allow_locked_test_eval(self) -> bool:
        return bool(self._config.real_lua and (self._config.options or {}).get("allow_locked_test_eval"))

    @property
    def supports_masked_step(self) -> bool:
        with self._lock:
            owner = self._owner
            return owner is not None and hasattr(owner.lib, "dst_pool_step_masked")

    @property
    def supports_next_seeds(self) -> bool:
        with self._lock:
            owner = self._owner
            return owner is not None and hasattr(owner.lib, "dst_pool_step_with_next_seeds")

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
    def step_charlie_hits(self) -> np.ndarray | None:
        with self._lock:
            self._require_open()
            return self._step_charlie_hits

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

    def step(self, actions_u8: np.ndarray, *, copy=True,
             active_mask: np.ndarray | None = None, next_seeds: np.ndarray | None = None):
        if active_mask is not None and next_seeds is not None:
            raise ValueError("active_mask and next_seeds are mutually exclusive")
        with self._lock:
            owner = self._require_open()
            act = _buffer("actions_u8", actions_u8, (self.num_envs, 4), np.uint8)
            rewards = _buffer("rewards", self._rewards, (self.num_envs,), np.float32)
            dones = _buffer("dones", self._dones, (self.num_envs,), np.uint8)
            if active_mask is not None:
                if not hasattr(owner.lib, "dst_pool_step_masked"):
                    raise RuntimeError("libdst_rl missing dst_pool_step_masked")
                mask = _buffer("active_mask", active_mask, (self.num_envs,), np.uint8)
                if (mask > 1).any():
                    raise ValueError("active_mask must be binary (0 or 1)")
                rc = owner.lib.dst_pool_step_masked(
                    owner.ptr, act.ctypes.data_as(ct.POINTER(NativeAction)),
                    mask.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                    rewards.ctypes.data_as(ct.POINTER(ct.c_float)),
                    dones.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                )
            elif next_seeds is not None:
                if not hasattr(owner.lib, "dst_pool_step_with_next_seeds"):
                    raise RuntimeError("libdst_rl missing dst_pool_step_with_next_seeds")
                seeds = _buffer("next_seeds", next_seeds, (self.num_envs,), np.uint64)
                rc = owner.lib.dst_pool_step_with_next_seeds(
                    owner.ptr, act.ctypes.data_as(ct.POINTER(NativeAction)),
                    seeds.ctypes.data_as(ct.POINTER(ct.c_uint64)),
                    rewards.ctypes.data_as(ct.POINTER(ct.c_float)),
                    dones.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                )
            else:
                rc = owner.lib.dst_pool_step(
                    owner.ptr, act.ctypes.data_as(ct.POINTER(NativeAction)),
                    rewards.ctypes.data_as(ct.POINTER(ct.c_float)),
                    dones.ctypes.data_as(ct.POINTER(ct.c_uint8)),
                )
            if rc:
                raise RuntimeError(f"dst_pool_step failed with code {rc} (check legal masks and unused bytes)")
            result = (*self._views, rewards, dones)
            return tuple(x.copy() for x in result) if copy else result

    def close(self) -> None:
        with self._lock:
            for field in ("_views", "_priv", "_outcomes", "_step_damage", "_step_charlie_hits", "_owner"):
                object.__setattr__(self, field, None)


def _allocate_worker_budget(lane_counts: Sequence[int], total_workers: int) -> list[int]:
    """Distribute one global worker budget across packed pools (respecting [1, min(lanes, 256)])."""
    if type(total_workers) is not int or total_workers < 1:
        raise ValueError("num_workers must be a positive integer")
    count = len(lane_counts)
    if total_workers < count:
        raise ValueError(f"num_workers={total_workers} is smaller than the {count} required native pools")
    caps = [min(lanes, 256) for lanes in lane_counts]
    budget = min(total_workers, sum(caps))
    alloc = [1] * count
    remaining = budget - count
    if remaining <= 0:
        return alloc
    # Proportional largest-remainder distribution among pools with spare capacity.
    while remaining > 0:
        spare = [i for i in range(count) if alloc[i] < caps[i]]
        if not spare:
            break
        weight_sum = sum(lane_counts[i] for i in spare)
        quotas = [(i, remaining * lane_counts[i] / weight_sum) for i in spare]
        added = 0
        for i, q in quotas:
            inc = min(caps[i] - alloc[i], int(q))
            alloc[i] += inc
            added += inc
        remaining -= added
        if remaining > 0:
            remainders = {i: q - int(q) for i, q in quotas}
            order = sorted(
                (i for i in spare if alloc[i] < caps[i]),
                key=lambda i: remainders[i],
                reverse=True,
            )
            if not order:
                break
            for i in order[:remaining]:
                if alloc[i] < caps[i]:
                    alloc[i] += 1
                    remaining -= 1
    return alloc


def _pack_real_lua_configs(configs: Sequence[PoolConfig],
                           pack_workers: int | None = None) -> list[PoolConfig]:
    """Merge contiguous same-shard fixed-scenario real-Lua configs into lane_scenarios pools.

    Respects both MAX_POOL_ENVS and the 65,536-byte dst_pool_create_with_config JSON limit,
    derives each lane strictly from the validated singleton scenario_mix name (never a
    caller-provided ScenarioSpec alias), and distributes a single global worker budget across
    all resulting pools. Callers using this helper must supply explicit per-lane seeds.
    """
    raw_groups: list[list[PoolConfig]] = []
    i = 0
    n_cfg = len(configs)
    while i < n_cfg:
        cfg = configs[i]
        opts = cfg.options or {}
        mix = opts.get("scenario_mix")
        if not (cfg.real_lua and mix is not None and len(set(mix)) == 1):
            raw_groups.append([cfg])
            i += 1
            continue
        base_key = {k: v for k, v in opts.items() if k not in ("scenario_mix", "lane_scenarios", "num_workers")}
        base_spec = scenarios_for_shard(cfg.spec.shard)[0]
        group = [cfg]
        lane_names = [mix[0]] * cfg.num_envs
        j = i + 1
        while j < n_cfg:
            nxt = configs[j]
            nopts = nxt.options or {}
            nmix = nopts.get("scenario_mix")
            if (not nxt.real_lua or nmix is None or len(set(nmix)) != 1
                    or nxt.spec.shard != cfg.spec.shard or nxt.seed != cfg.seed):
                break
            nkey = {k: v for k, v in nopts.items() if k not in ("scenario_mix", "lane_scenarios", "num_workers")}
            if nkey != base_key:
                break
            cand_envs = len(lane_names) + nxt.num_envs
            if cand_envs > MAX_POOL_ENVS:
                break
            cand_lanes = lane_names + [nmix[0]] * nxt.num_envs
            # Reserve worst-case JSON size (incl. 3-digit num_workers) against the C-ABI 64 KiB cap.
            probe_opts = dict(base_key, lane_scenarios=cand_lanes, num_workers=256)
            probe_cfg = PoolConfig(cand_envs, base_spec.scenario_id, cfg.seed, True, probe_opts)
            if len(_constructor_json(probe_cfg)) > MAX_CONSTRUCTOR_JSON_BYTES:
                break
            group.append(nxt)
            lane_names = cand_lanes
            j += 1
        raw_groups.append(group)
        i = j

    packed: list[PoolConfig] = []
    for group in raw_groups:
        if len(group) == 1:
            packed.append(group[0])
            continue
        cfg0 = group[0]
        opts0 = cfg0.options or {}
        base_key = {k: v for k, v in opts0.items() if k not in ("scenario_mix", "lane_scenarios", "num_workers")}
        lane_scenarios = [c.options["scenario_mix"][0] for c in group for _ in range(c.num_envs)]
        total_envs = len(lane_scenarios)
        base_spec = scenarios_for_shard(cfg0.spec.shard)[0]
        merged_opts = dict(base_key, lane_scenarios=lane_scenarios)
        if all((c.options or {}).get("num_workers") is not None for c in group):
            merged_opts["num_workers"] = min(
                total_envs, 256, sum(int(c.options["num_workers"]) for c in group)
            )
        packed.append(PoolConfig(total_envs, base_spec.scenario_id, cfg0.seed, True, merged_opts))

    if pack_workers is not None:
        real_indices = [idx for idx, c in enumerate(packed) if c.real_lua]
        if real_indices:
            alloc = _allocate_worker_budget([packed[idx].num_envs for idx in real_indices], pack_workers)
            for idx, w in zip(real_indices, alloc, strict=True):
                c = packed[idx]
                packed[idx] = PoolConfig(c.num_envs, c.scenario, c.seed, c.real_lua,
                                         dict(c.options or {}, num_workers=w))
    return packed


class MultiScenarioPool(_NonCopyable):
    """Own one native pool per group. Single-pool batches avoid extra copies."""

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
        self._outcomes = (np.empty(self.num_envs, np.uint8)
                          if all(available) and len(self.pools) > 1 else None)
        dmg_avail = [p.step_damage is not None for p in pools]
        if any(dmg_avail) and not all(dmg_avail):
            raise ValueError("all component pools must have the same step_damage availability")
        self._step_damage = (np.empty(self.num_envs, np.float32)
                             if all(dmg_avail) and len(self.pools) > 1 else None)
        charlie_avail = [getattr(p, "step_charlie_hits", None) is not None for p in pools]
        if any(charlie_avail) and not all(charlie_avail):
            raise ValueError("all component pools must have the same step_charlie_hits availability")
        self._step_charlie_hits = (np.empty(self.num_envs, np.uint32)
                                   if all(charlie_avail) and len(self.pools) > 1 else None)
        cadences = {p.ticks_per_step for p in pools}
        if len(cadences) != 1:
            raise ValueError("all component pools must have the same ticks_per_step")
        self.ticks_per_step = next(iter(cadences))
        self._refresh_outcomes()

    @property
    def supports_masked_step(self) -> bool:
        return all(p.supports_masked_step for p in self.pools)

    @property
    def supports_next_seeds(self) -> bool:
        return all(p.supports_next_seeds for p in self.pools)

    @property
    def outcomes(self) -> np.ndarray | None:
        if len(self.pools) == 1:
            return self.pools[0].outcomes
        if self._outcomes is None:
            return None
        return np.frombuffer(memoryview(self._outcomes).toreadonly(), dtype=np.uint8)

    @property
    def step_damage(self) -> np.ndarray | None:
        if len(self.pools) == 1:
            return self.pools[0].step_damage
        if self._step_damage is None:
            return None
        return np.frombuffer(memoryview(self._step_damage).toreadonly(), dtype=np.float32)

    @property
    def step_charlie_hits(self) -> np.ndarray | None:
        if len(self.pools) == 1:
            return getattr(self.pools[0], "step_charlie_hits", None)
        if self._step_charlie_hits is None:
            return None
        return np.frombuffer(memoryview(self._step_charlie_hits).toreadonly(), dtype=np.uint32)

    def _refresh_outcomes(self):
        if self._outcomes is not None:
            for pool, lanes in zip(self.pools, self.slices):
                self._outcomes[lanes] = pool.outcomes
        if self._step_damage is not None:
            for pool, lanes in zip(self.pools, self.slices):
                self._step_damage[lanes] = pool.step_damage
        if self._step_charlie_hits is not None:
            for pool, lanes in zip(self.pools, self.slices):
                self._step_charlie_hits[lanes] = pool.step_charlie_hits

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
        if len(self.pools) == 1:
            return self.pools[0].priv_obs
        parts = [p.priv_obs for p in self.pools]
        return None if parts[0] is None else np.concatenate(parts)

    def _check_inputs(self, **inputs):
        for pool in self.pools:
            outputs = (*pool.views, pool._rewards, pool._dones, pool.priv_obs,
                       pool.outcomes, self._outcomes, pool.step_damage, self._step_damage,
                       getattr(pool, "step_charlie_hits", None), self._step_charlie_hits)
            for name, array in inputs.items():
                if isinstance(array, np.ndarray) and any(
                        np.shares_memory(array, out) for out in outputs if out is not None):
                    raise ValueError(f"{name} overlaps a component pool output buffer")

    def _validate_locked_seeds(self, seeds: np.ndarray | None, mask: np.ndarray | None = None) -> None:
        if seeds is None:
            return
        for pool, sl in zip(self.pools, self.slices):
            if not getattr(pool, "allow_locked_test_eval", False):
                continue
            pool_seeds = seeds[sl]
            if mask is not None:
                pool_seeds = pool_seeds[mask[sl] != 0]
            if pool_seeds.size and (pool_seeds < 1_000_000).any():
                raise ValueError("locked test evaluation requires held-out seeds >= 1_000_000")

    def reset(self, env_mask=None, seeds=None):
        self._check_inputs(env_mask=env_mask, seeds=seeds)
        if env_mask is not None:
            env_mask = _buffer("env_mask", env_mask, (self.num_envs,), np.uint8)
        if seeds is not None:
            seeds = _buffer("seeds", seeds, (self.num_envs,), np.uint64)
        if env_mask is not None and (env_mask > 1).any():
            raise ValueError("env_mask must be binary (0 or 1)")
        self._validate_locked_seeds(seeds, env_mask)
        if len(self.pools) == 1:
            return self.pools[0].reset(env_mask, seeds, copy=True)
        parts = [p.reset(None if env_mask is None else env_mask[s], None if seeds is None else seeds[s],
                         copy=False) for p, s in zip(self.pools, self.slices)]
        self._refresh_outcomes()
        return tuple(np.concatenate(arrays) for arrays in zip(*parts))

    def step(self, actions_u8, *, active_mask=None, next_seeds=None):
        if active_mask is not None and next_seeds is not None:
            raise ValueError("active_mask and next_seeds are mutually exclusive")
        self._check_inputs(actions=actions_u8, active_mask=active_mask, next_seeds=next_seeds)
        actions = _buffer("actions_u8", actions_u8, (self.num_envs, 4), np.uint8)
        if active_mask is not None:
            active_mask = _buffer("active_mask", active_mask, (self.num_envs,), np.uint8)
            if (active_mask > 1).any():
                raise ValueError("active_mask must be binary (0 or 1)")
        if next_seeds is not None:
            next_seeds = _buffer("next_seeds", next_seeds, (self.num_envs,), np.uint64)
        self._validate_locked_seeds(next_seeds, None)
        if len(self.pools) == 1:
            p0 = self.pools[0]
            if active_mask is None:
                validate_actions(actions, p0.views[2])
            else:
                act_rows = active_mask != 0
                if act_rows.any():
                    validate_actions(actions[act_rows], p0.views[2][act_rows])
            return p0.step(actions, copy=True, active_mask=active_mask, next_seeds=next_seeds)
        masks = np.concatenate([p.views[2] for p in self.pools])
        if active_mask is None:
            validate_actions(actions, masks)
        else:
            act_rows = active_mask != 0
            if act_rows.any():
                validate_actions(actions[act_rows], masks[act_rows])
        parts = [p.step(actions[s], copy=False,
                        active_mask=None if active_mask is None else active_mask[s],
                        next_seeds=None if next_seeds is None else next_seeds[s])
                 for p, s in zip(self.pools, self.slices)]
        self._refresh_outcomes()
        return tuple(np.concatenate(arrays) for arrays in zip(*parts))

    def close(self):
        for pool in self.pools:
            pool.close()
