"""General DST RL Combat training, evaluation, Behavior Runner & loopback serving package (`combat_v1`).

Frozen master contract: `docs/COMBAT_ONTOLOGY.md` (DST Build 768999).
- 100% client-visible flat observation tensor (`OBS_DIM = 840` float32, 3,360 B/env, 32-byte aligned)
- Factored action space: `MOVE_ACTIONS = 17` (`0 = STOP`, `1..=16` compass) + `VERB_ACTIONS = 40`
  (`0..=23` utility verbs + `24..=39` pointer `ATTACK(slot_k)` over the 16 mob tokens)
- Ancient Guardian (`minotaur`) remains exclusively on `sim/train/` (`127.0.0.1:8767`).
- General combat RL serves loopback-only on `127.0.0.1:8769`.
"""

from __future__ import annotations

import hashlib

# ---------------------------------------------------------------------------
# Frozen `combat_v1` ABI, tensor layout & timing constants
# ---------------------------------------------------------------------------
OBS_SCHEMA_VERSION = "combat_v1"
FFI_ABI_VERSION = 1

SIM_TICK_HZ = 30
POLICY_HZ = 10
TICKS_PER_STEP = 3
FRAME_SECS = 1.0 / SIM_TICK_HZ
STEP_SECS = TICKS_PER_STEP / SIM_TICK_HZ

SELF_DIM = 60
GOAL_DIM = 12
MAX_MOBS = 16
MOB_FEAT_DIM = 32
MOB_BLOCK_DIM = MAX_MOBS * MOB_FEAT_DIM  # 512
MAX_HAZARDS = 12
HAZARD_FEAT_DIM = 16
HAZARD_BLOCK_DIM = MAX_HAZARDS * HAZARD_FEAT_DIM  # 192
NUM_RAYS = 16
RAY_FEAT_DIM = 4
RAY_BLOCK_DIM = NUM_RAYS * RAY_FEAT_DIM  # 64

SELF_OFFSET = 0
GOAL_OFFSET = SELF_OFFSET + SELF_DIM            # 60
MOB_OFFSET = GOAL_OFFSET + GOAL_DIM             # 72
HAZARD_OFFSET = MOB_OFFSET + MOB_BLOCK_DIM      # 584
RAY_OFFSET = HAZARD_OFFSET + HAZARD_BLOCK_DIM   # 776
OBS_DIM = RAY_OFFSET + RAY_BLOCK_DIM            # 840

NUM_SPECIES = 40
SPECIES_COUNT = NUM_SPECIES
NUM_UNIFIED_ANIMS = 10
UNIFIED_ANIM_COUNT = NUM_UNIFIED_ANIMS
NUM_HAZARD_KINDS = 18
HAZARD_KIND_COUNT = NUM_HAZARD_KINDS
NUM_GOAL_MODES = 4
GOAL_MODE_COUNT = NUM_GOAL_MODES

MOVE_ACTIONS = 17
UTILITY_VERBS = 24
POINTER_ATTACK_VERBS = MAX_MOBS  # 16
VERB_ACTIONS = UTILITY_VERBS + POINTER_ATTACK_VERBS  # 40
ATTACK_SLOT_OFFSET = UTILITY_VERBS  # 24..=39

# Observation range & geometry constants (docs/COMBAT_ONTOLOGY.md §4.2)
ENTITY_OBS_RANGE = 32.0
AMBIENT_LIGHT_OBS_RANGE = 18.0
OBSTACLE_OBS_RANGE = 14.0
RAY_MAX_RANGE = 20.0
INTERACT_RANGE = 3.5
PANFLUTE_RANGE = 15.0
PANFLUTE_SLEEP_SECS = 20.0
GLOWBERRY_DURATION_SECS = 60.0
GLOWBERRY_MAX_RADIUS = 3.0
GLOWBERRY_VISION_RADIUS_CUTOFF = 1.95
LANTERN_MIN_RADIUS = 3.0
LANTERN_MAX_RADIUS = 5.0
TORCH_SKILL_LIGHT_RADIUS = 5.0
TORCH_BASE_LIGHT_RADIUS = 2.0
TORCH_SKILL_DURATION_SECS = 150.0
TORCH_BASE_DURATION_SECS = 75.0
WILSON_MAX_HP = 150.0
WILSON_MAX_HUNGER = 150.0
WILSON_MAX_SANITY = 200.0
WILSON_PHYS_RADIUS = 0.5
WILSON_BASE_MELEE_RANGE = 2.0

DEFAULT_SERVE_HOST = "127.0.0.1"
DEFAULT_SERVE_PORT = 8769


def _fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


# Exact FNV-1a 64-bit schema & engine locks synced with `sim/dst-combat-sim/src/config.rs` (#215, SIM_SEMANTICS_REV=7).
EXPECTED_OBS_SCHEMA_HASH = 0x979C_2640_0F3B_D3F6
EXPECTED_ENGINE_FINGERPRINT = 0x9B3E_C38F_75BD_4C85
SCHEMA_HASH_SYNCED_WITH_RUST = True

# Verified `.local/combat_arenas/` DSTCA001 v1 SHA-256 locks (docs/COMBAT_ONTOLOGY.md §5.2)
ARENA_FORMAT_MAGIC = b"DSTCA001"
ARENA_FORMAT_VERSION = 1
EXPECTED_ARENA_BANK_SHA256 = {
    "manifest.json": "2934713133f1b2eba268988382849663128a0bcee633aba6c5cdebabe21208fe",
    "train.bin": "5bf889f94054302efcfc7b9f45ec349f23df736755c0b295c5a2399bc7a8094b",
    "val.bin": "5e9926766fd8b8733e6cae596bc40974b70dec34c3fc60fe6713d9383fc72cda",
    "test.bin": "971a96df39c569fd4e0f57ce176aebcee31228e921c3262baa02fc40c4585095",
}

# ---------------------------------------------------------------------------
# Canonical Enums (docs/COMBAT_ONTOLOGY.md §2.2, §4.1, §4.3)
# ---------------------------------------------------------------------------

GOAL_MODE_NAMES: tuple[str, ...] = (
    "ENGAGE_TARGET",
    "CLEAR_HOSTILES",
    "DEFEND_ONLY",
    "EVADE_AND_ESCAPE",
)
GOAL_MODE_TO_ID: dict[str, int] = {
    "ENGAGE_TARGET": 0,
    "engage_target": 0,
    "CLEAR_HOSTILES": 1,
    "clear_hostiles": 1,
    "DEFEND_ONLY": 2,
    "defend_only": 2,
    "EVADE_AND_ESCAPE": 3,
    "evade_and_escape": 3,
}
GOAL_ENGAGE_TARGET = 0
GOAL_CLEAR_HOSTILES = 1
GOAL_DEFEND_ONLY = 2
GOAL_EVADE_AND_ESCAPE = 3

SPECIES_NAMES: tuple[str, ...] = (
    "spider",               # 0
    "spider_warrior",       # 1
    "spider_hider",         # 2
    "spider_spitter",       # 3
    "spider_dropper",       # 4
    "tallbird",             # 5
    "beefalo",              # 6
    "werepig",              # 7
    "frankenpig",           # 8
    "pigman",               # 9
    "hound",                # 10
    "firehound",            # 11
    "icehound",             # 12
    "merm",                 # 13
    "bee",                  # 14
    "killerbee",            # 15
    "frog",                 # 16
    "butterfly",            # 17
    "mole",                 # 18
    "bunnyman",             # 19
    "bunnyman_beardlord",   # 20
    "slurtle",              # 21
    "snurtle",              # 22
    "worm",                 # 23
    "monkey_normal",        # 24
    "monkey_nightmare",     # 25
    "knight",               # 26
    "knight_nightmare",     # 27
    "bishop",               # 28
    "bishop_nightmare",     # 29
    "rook",                 # 30
    "rook_nightmare",       # 31
    "crawlinghorror",       # 32
    "crawlingnightmare",    # 33
    "terrorbeak",           # 34
    "nightmarebeak",        # 35
    "ruinsnightmare",       # 36
    "bat",                  # 37
    "slurper",              # 38
    "unknown_other",        # 39
)
assert len(SPECIES_NAMES) == NUM_SPECIES
SPECIES_NAME_TO_ID: dict[str, int] = {name: i for i, name in enumerate(SPECIES_NAMES)}

# Explicit Pan Flute immunity set (docs/COMBAT_ONTOLOGY.md §1, §2.2):
# frankenpig keeps the "sleeper" tag with resistance = math.huge -> MUST be explicitly excluded!
PANFLUTE_IMMUNE_SPECIES: frozenset[int] = frozenset(
    {
        8,   # frankenpig
        17,  # butterfly
        21,  # slurtle
        22,  # snurtle
        23,  # worm
        32,  # crawlinghorror
        33,  # crawlingnightmare
        34,  # terrorbeak
        35,  # nightmarebeak
        36,  # ruinsnightmare
    }
)

# Active fightable species (all 37 combat species + butterfly/mole)
ACTIVE_COMBAT_SPECIES_IDS: tuple[int, ...] = tuple(
    i for i in range(NUM_SPECIES - 1) if i not in (17, 18)
)

UNIFIED_ANIM_NAMES: tuple[str, ...] = (
    "IDLE",                # 0
    "MOVE",                # 1
    "WINDUP",              # 2
    "ATTACK_ACTIVE",       # 3
    "RECOVERY",            # 4
    "HIT_FLINCH",          # 5
    "SLEEP",               # 6
    "SHELL_HIDE",          # 7
    "BURROW_OR_TELEPORT",  # 8
    "OTHER",               # 9
)
assert len(UNIFIED_ANIM_NAMES) == NUM_UNIFIED_ANIMS
UNIFIED_ANIM_TO_ID: dict[str, int] = {name: i for i, name in enumerate(UNIFIED_ANIM_NAMES)}

ANIM_IDLE = 0
ANIM_MOVE = 1
ANIM_WINDUP = 2
ANIM_ATTACK_ACTIVE = 3
ANIM_RECOVERY = 4
ANIM_HIT_FLINCH = 5
ANIM_SLEEP = 6
ANIM_SHELL_HIDE = 7
ANIM_BURROW_OR_TELEPORT = 8
ANIM_OTHER = 9

HAZARD_KIND_NAMES: tuple[str, ...] = (
    "SPITTER_SPIT",               # 0  (tier 0)
    "MONKEY_POOP",                # 1  (tier 0)
    "RUINSNIGHTMARE_HORN",        # 2  (tier 0)
    "BISHOP_TARGET_FX",           # 3  (tier 0)
    "BISHOP_BLAST_FX",            # 4  (tier 0)
    "ROOK_CHARGE_LANE",           # 5  (tier 0)
    "HOUNDFIRE_OR_FIRE",          # 6  (tier 1)
    "FALLING_DEBRIS",             # 7  (tier 0)
    "NIGHTMARE_FISSURE",          # 8  (tier 1)
    "SPIDERWEB_ZONE",             # 9  (tier 3)
    "DROPPED_LANTERN",            # 10 (tier 2)
    "GROUND_TORCH",               # 11 (tier 2)
    "CAMPFIRE_OR_AMBIENT_LIGHT",  # 12 (tier 3)
    "DROPPED_GEAR",               # 13 (tier 2)
    "DESTRUCTIBLE_OBSTACLE",      # 14 (tier 4)
    "PERMANENT_BARRIER",          # 15 (tier 4)
    "WATER_OR_POND",              # 16 (tier 4)
    "OTHER_HAZARD",               # 17 (tier 4)
)
assert len(HAZARD_KIND_NAMES) == NUM_HAZARD_KINDS
HAZARD_KIND_TO_ID: dict[str, int] = {name: i for i, name in enumerate(HAZARD_KIND_NAMES)}

HAZ_SPITTER_SPIT = 0
HAZ_MONKEY_POOP = 1
HAZ_RUINSNIGHTMARE_HORN = 2
HAZ_BISHOP_TARGET_FX = 3
HAZ_BISHOP_BLAST_FX = 4
HAZ_ROOK_CHARGE_LANE = 5
HAZ_HOUNDFIRE_OR_FIRE = 6
HAZ_FALLING_DEBRIS = 7
HAZ_NIGHTMARE_FISSURE = 8
HAZ_SPIDERWEB_ZONE = 9
HAZ_DROPPED_LANTERN = 10
HAZ_GROUND_TORCH = 11
HAZ_CAMPFIRE_OR_AMBIENT_LIGHT = 12
HAZ_DROPPED_GEAR = 13
HAZ_DESTRUCTIBLE_OBSTACLE = 14
HAZ_PERMANENT_BARRIER = 15
HAZ_WATER_OR_POND = 16
HAZ_OTHER_HAZARD = 17

HAZARD_PRIORITY_TIER: tuple[int, ...] = (
    0,  # 0  SPITTER_SPIT
    0,  # 1  MONKEY_POOP
    0,  # 2  RUINSNIGHTMARE_HORN
    0,  # 3  BISHOP_TARGET_FX
    0,  # 4  BISHOP_BLAST_FX
    0,  # 5  ROOK_CHARGE_LANE
    1,  # 6  HOUNDFIRE_OR_FIRE
    0,  # 7  FALLING_DEBRIS
    1,  # 8  NIGHTMARE_FISSURE
    3,  # 9  SPIDERWEB_ZONE
    2,  # 10 DROPPED_LANTERN
    2,  # 11 GROUND_TORCH
    3,  # 12 CAMPFIRE_OR_AMBIENT_LIGHT
    2,  # 13 DROPPED_GEAR
    4,  # 14 DESTRUCTIBLE_OBSTACLE
    4,  # 15 PERMANENT_BARRIER
    4,  # 16 WATER_OR_POND
    4,  # 17 OTHER_HAZARD
)
assert len(HAZARD_PRIORITY_TIER) == NUM_HAZARD_KINDS

# Verb IDs (`0..=23` utility + `24..=39` pointer `ATTACK_SLOT_0..15`)
V_NONE = 0
V_EQUIP_HAMBAT = 1
V_EQUIP_SPEAR = 2
V_EQUIP_AXE = 3
V_EQUIP_PICKAXE = 4
V_UNEQUIP_HANDS = 5
V_EQUIP_FOOTBALLHAT = 6
V_EQUIP_ARMORWOOD = 7
V_DETACH_HEAD = 8
V_PICKUP_GROUND_GEAR = 9
V_EQUIP_LANTERN = 10
V_EQUIP_TORCH = 11
V_DROP_LANTERN = 12
V_PICKUP_LANTERN = 13
V_TOSS_TORCH = 14
V_PICKUP_TORCH = 15
V_REFUEL_LANTERN = 16
V_EAT_GLOWBERRY = 17
V_EAT_HEAL_QUICK = 18
V_EAT_HEAL_MEAT = 19
V_PLAY_PANFLUTE = 20
V_CRAFT_TORCH = 21
V_CRAFT_FOOTBALLHAT = 22
V_CRAFT_ARMORWOOD = 23

UTILITY_VERB_NAMES: tuple[str, ...] = (
    "NONE",                # 0
    "EQUIP_HAMBAT",        # 1
    "EQUIP_SPEAR",         # 2
    "EQUIP_AXE",           # 3
    "EQUIP_PICKAXE",       # 4
    "UNEQUIP_HANDS",       # 5
    "EQUIP_FOOTBALLHAT",   # 6
    "EQUIP_ARMORWOOD",     # 7
    "DETACH_HEAD",         # 8
    "PICKUP_GROUND_GEAR",  # 9
    "EQUIP_LANTERN",       # 10
    "EQUIP_TORCH",         # 11
    "DROP_LANTERN",        # 12
    "PICKUP_LANTERN",      # 13
    "TOSS_TORCH",          # 14
    "PICKUP_TORCH",        # 15
    "REFUEL_LANTERN",      # 16
    "EAT_GLOWBERRY",       # 17
    "EAT_HEAL_QUICK",      # 18
    "EAT_HEAL_MEAT",       # 19
    "PLAY_PANFLUTE",       # 20
    "CRAFT_TORCH",         # 21
    "CRAFT_FOOTBALLHAT",   # 22
    "CRAFT_ARMORWOOD",     # 23
)
assert len(UTILITY_VERB_NAMES) == UTILITY_VERBS

POINTER_VERB_NAMES: tuple[str, ...] = tuple(
    f"ATTACK_SLOT_{k}" for k in range(MAX_MOBS)
)
VERB_NAMES: tuple[str, ...] = UTILITY_VERB_NAMES + POINTER_VERB_NAMES
assert len(VERB_NAMES) == VERB_ACTIONS
VERB_NAME_TO_ID: dict[str, int] = {name: i for i, name in enumerate(VERB_NAMES)}


def attack_slot_verb(slot_idx: int) -> int:
    if slot_idx < 0 or slot_idx >= MAX_MOBS:
        raise ValueError(f"slot_idx must be in 0..{MAX_MOBS - 1}, got {slot_idx}")
    return ATTACK_SLOT_OFFSET + slot_idx


def is_attack_verb(verb_id: int) -> bool:
    return ATTACK_SLOT_OFFSET <= verb_id < VERB_ACTIONS


# Disjoint Train / Validation / Locked Final Test seed ranges (docs/COMBAT_ONTOLOGY.md §7.1)
TRAIN_SEED_MIN = 0
TRAIN_SEED_MAX = 999_999
VAL_SEED_MIN = 1_000_000
VAL_SEED_MAX = 1_999_999
TEST_SEED_MIN = 2_000_000
TEST_SEED_MAX = 2_999_999

# Stratified evaluation tiers (docs/COMBAT_ONTOLOGY.md §7.3)
EVAL_TIER_NAMES: tuple[str, ...] = (
    "singles",
    "groups",
    "herds",
    "waves",
    "ruins",
    "escape",
)

# Frozen acceptance targets by tier
TIER_TARGET_WIN_RATE: dict[str, float] = {
    "singles": 0.95,
    "groups": 0.90,
    "herds": 0.90,
    "waves": 0.85,
    "ruins": 0.85,
    "escape": 0.85,
}
TIER_TARGET_AVG_HITS: dict[str, float] = {
    "singles": 1.0,
    "groups": 2.0,
    "herds": 2.0,
    "waves": 3.5,
    "ruins": 3.5,
    "escape": 1.5,
}
MIN_PER_SPECIES_WIN_RATE = 0.90


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
