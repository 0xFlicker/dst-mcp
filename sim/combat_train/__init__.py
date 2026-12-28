"""General DST RL Combat training, evaluation, Behavior Runner & loopback serving package (`combat_v2`).

Frozen master contract: `combat_v2` (`SIM_SEMANTICS_REV = 14`, DST Build 768999).
- 100% client-visible flat observation tensor (`OBS_DIM = 965` float32, 3,860 B/env):
  - `self_state[69]` (`0..69`): vitals, kinematics, speed mult, abstract weapon/armor/craftability, `is_insulated`
  - `goal_cond[16]` (`69..85`): goal mode, flee bearing, budgets, craft/loot flags
  - `mob_tokens[16, 33]` (`85..613`): visible mobs sorted by priority/dist/guid + `secs_since_last_attack`
  - `hazard_tokens[12, 16]` (`613..805`): active projectiles, fires, lights, webs, barriers
  - `loot_tokens[8, 12]` (`805..901`): dropped gear, urgent meat/pigskin, wanted mob drops, supplies
  - `rays_16[16, 4]` (`901..965`): 16-compass passability/web/light/road rays (`proj > 0` invariant)
- Factored action space: `MOVE_ACTIONS = 17` (`0 = STOP`, `1..=16` compass) + `VERB_ACTIONS = 44`:
  - `0..=19` abstract utility verbs (`EQUIP_BEST_WEAPON`, `EQUIP_SPEED_ITEM`, `EQUIP_BEST_*_ARMOR`,
    `DETACH_HEAD`, light management, heals/panflute, `CRAFT_{TORCH,ARMOR,WEAPON}`)
  - `20..=35` pointer `ATTACK_SLOT_0..15` over the 16 mob tokens
  - `36..=43` pointer `PICKUP_LOOT_0..7` over the 8 loot/gear tokens
- Ancient Guardian (`minotaur`) remains exclusively on `sim/train/` (`127.0.0.1:8767`).
- General combat RL serves loopback-only on `127.0.0.1:8769`.
"""

from __future__ import annotations

import hashlib

# ---------------------------------------------------------------------------
# Frozen `combat_v2` ABI, tensor layout & timing constants
# ---------------------------------------------------------------------------
OBS_SCHEMA_VERSION = "combat_v2"
FFI_ABI_VERSION = 2

SIM_TICK_HZ = 30
POLICY_HZ = 10
TICKS_PER_STEP = 3
FRAME_SECS = 1.0 / SIM_TICK_HZ
STEP_SECS = TICKS_PER_STEP / SIM_TICK_HZ

SELF_DIM = 69
GOAL_DIM = 16
MAX_MOBS = 16
MOB_FEAT_DIM = 33
MOB_BLOCK_DIM = MAX_MOBS * MOB_FEAT_DIM          # 528
MAX_HAZARDS = 12
HAZARD_FEAT_DIM = 16
HAZARD_BLOCK_DIM = MAX_HAZARDS * HAZARD_FEAT_DIM  # 192
MAX_LOOT = 8
LOOT_FEAT_DIM = 12
LOOT_BLOCK_DIM = MAX_LOOT * LOOT_FEAT_DIM         # 96
NUM_RAYS = 16
RAY_FEAT_DIM = 4
RAY_BLOCK_DIM = NUM_RAYS * RAY_FEAT_DIM           # 64

SELF_OFFSET = 0
GOAL_OFFSET = SELF_OFFSET + SELF_DIM              # 69
MOB_OFFSET = GOAL_OFFSET + GOAL_DIM               # 85
HAZARD_OFFSET = MOB_OFFSET + MOB_BLOCK_DIM        # 613
LOOT_OFFSET = HAZARD_OFFSET + HAZARD_BLOCK_DIM    # 805
RAY_OFFSET = LOOT_OFFSET + LOOT_BLOCK_DIM         # 901
OBS_DIM = RAY_OFFSET + RAY_BLOCK_DIM              # 965
assert OBS_DIM == 965

NUM_SPECIES = 43
SPECIES_COUNT = NUM_SPECIES
NUM_UNIFIED_ANIMS = 10
UNIFIED_ANIM_COUNT = NUM_UNIFIED_ANIMS
NUM_HAZARD_KINDS = 18
HAZARD_KIND_COUNT = NUM_HAZARD_KINDS
NUM_LOOT_KINDS = 4
LOOT_KIND_COUNT = NUM_LOOT_KINDS
NUM_GOAL_MODES = 4
GOAL_MODE_COUNT = NUM_GOAL_MODES
SCENARIO_COUNT = 87

SHARD_NAMES: tuple[str, ...] = ("all", "surface", "caves")
SHARD_SURFACE_SCENARIO_IDS: tuple[int, ...] = (
    0, 1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
    26, 28, 30, 32, 34, 39, 40, 41, 43, 44, 45, 46, 47, 48, 49, 50,
    51, 57, 59, 60, 61, 64, 68, 69, 70, 71, 72, 73, 75, 76, 77, 78,
    79, 80, 81, 82, 83, 84, 85, 86,
)
SHARD_CAVES_SCENARIO_IDS: tuple[int, ...] = (
    0, 1, 2, 3, 4, 19, 20, 21, 22, 23, 24, 25, 27, 29, 31, 32,
    33, 34, 35, 36, 37, 38, 40, 41, 42, 49, 50, 52, 53, 54, 55, 56,
    58, 62, 63, 64, 65, 66, 67, 68, 69, 70, 74,
)
assert len(SHARD_SURFACE_SCENARIO_IDS) == 56
assert len(SHARD_CAVES_SCENARIO_IDS) == 43
assert set(SHARD_SURFACE_SCENARIO_IDS) | set(SHARD_CAVES_SCENARIO_IDS) == set(range(SCENARIO_COUNT))

MOVE_ACTIONS = 17
UTILITY_VERBS = 20
POINTER_ATTACK_VERBS = MAX_MOBS                   # 16
POINTER_LOOT_VERBS = MAX_LOOT                     # 8
VERB_ACTIONS = UTILITY_VERBS + POINTER_ATTACK_VERBS + POINTER_LOOT_VERBS  # 44
ATTACK_SLOT_OFFSET = UTILITY_VERBS                # 20..=35
LOOT_SLOT_OFFSET = ATTACK_SLOT_OFFSET + POINTER_ATTACK_VERBS  # 36..=43
assert VERB_ACTIONS == 44

# Observation range & geometry constants (Build 768999)
ENTITY_OBS_RANGE = 32.0
AMBIENT_LIGHT_OBS_RANGE = 18.0
OBSTACLE_OBS_RANGE = 14.0
RAY_MAX_RANGE = 20.0
INTERACT_RANGE = 3.5
LOOT_INTERACT_RANGE = 8.0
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
WILSON_BASE_RUN_SPEED = 6.0

DEFAULT_SERVE_HOST = "127.0.0.1"
DEFAULT_SERVE_PORT = 8769


def _fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


# Exact FNV-1a 64-bit schema & engine locks synced with `sim/dst-combat-sim/src/config.rs` (`combat_v2`, `SIM_SEMANTICS_REV = 14`).
EXPECTED_OBS_SCHEMA_HASH = 0xA80246017155474F
EXPECTED_ENGINE_FINGERPRINT = 0x9AE4917EC3EDDEDF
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
# Canonical Enums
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

HANDS_ROLE_UNARMED = 0
HANDS_ROLE_MELEE = 1
HANDS_ROLE_LIGHT = 2
HANDS_ROLE_SPEED_TOOL = 3

LOOT_KIND_NAMES: tuple[str, ...] = (
    "DROPPED_GEAR",         # 0
    "URGENT_MEAT_PIGSKIN",  # 1
    "WANTED_MOB_DROP",      # 2
    "SUPPLY",               # 3
)
assert len(LOOT_KIND_NAMES) == NUM_LOOT_KINDS
LOOT_KIND_TO_ID: dict[str, int] = {name: i for i, name in enumerate(LOOT_KIND_NAMES)}
LOOT_DROPPED_GEAR = 0
LOOT_URGENT_MEAT_PIGSKIN = 1
LOOT_WANTED_MOB_DROP = 2
LOOT_SUPPLY = 3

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
    "lightninggoat",        # 40
    "lightninggoat_charged",# 41
    "otter",                # 42 (Marotter, rev 14)
)
assert len(SPECIES_NAMES) == NUM_SPECIES
SPECIES_NAME_TO_ID: dict[str, int] = {name: i for i, name in enumerate(SPECIES_NAMES)}

# Explicit Pan Flute immunity set (`frankenpig` carries "sleeper" with resistance = math.huge!)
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

ACTIVE_COMBAT_SPECIES_IDS: tuple[int, ...] = tuple(
    i for i in range(NUM_SPECIES) if i not in (17, 18, 39)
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

# Verb IDs (`0..=19` abstract utility + `20..=35` pointer `ATTACK_SLOT_0..15` + `36..=43` pointer `PICKUP_LOOT_0..7`)
V_NONE = 0
V_EQUIP_BEST_WEAPON = 1
V_EQUIP_SPEED_ITEM = 2
V_EQUIP_BEST_HEAD_ARMOR = 3
V_EQUIP_BEST_BODY_ARMOR = 4
V_DETACH_HEAD = 5
V_EQUIP_LANTERN = 6
V_EQUIP_TORCH = 7
V_DROP_LANTERN = 8
V_PICKUP_LANTERN = 9
V_TOSS_TORCH = 10
V_PICKUP_TORCH = 11
V_REFUEL_LANTERN = 12
V_EAT_GLOWBERRY = 13
V_EAT_HEAL_QUICK = 14
V_EAT_HEAL_MEAT = 15
V_PLAY_PANFLUTE = 16
V_CRAFT_TORCH = 17
V_CRAFT_ARMOR = 18
V_CRAFT_WEAPON = 19

UTILITY_VERB_NAMES: tuple[str, ...] = (
    "NONE",                   # 0
    "EQUIP_BEST_WEAPON",      # 1
    "EQUIP_SPEED_ITEM",       # 2
    "EQUIP_BEST_HEAD_ARMOR",  # 3
    "EQUIP_BEST_BODY_ARMOR",  # 4
    "DETACH_HEAD",            # 5
    "EQUIP_LANTERN",          # 6
    "EQUIP_TORCH",            # 7
    "DROP_LANTERN",           # 8
    "PICKUP_LANTERN",         # 9
    "TOSS_TORCH",             # 10
    "PICKUP_TORCH",           # 11
    "REFUEL_LANTERN",         # 12
    "EAT_GLOWBERRY",          # 13
    "EAT_HEAL_QUICK",         # 14
    "EAT_HEAL_MEAT",          # 15
    "PLAY_PANFLUTE",          # 16
    "CRAFT_TORCH",            # 17
    "CRAFT_ARMOR",            # 18
    "CRAFT_WEAPON",           # 19
)
assert len(UTILITY_VERB_NAMES) == UTILITY_VERBS

POINTER_ATTACK_VERB_NAMES: tuple[str, ...] = tuple(
    f"ATTACK_SLOT_{k}" for k in range(MAX_MOBS)
)
POINTER_LOOT_VERB_NAMES: tuple[str, ...] = tuple(
    f"PICKUP_LOOT_{k}" for k in range(MAX_LOOT)
)
POINTER_VERB_NAMES: tuple[str, ...] = POINTER_ATTACK_VERB_NAMES + POINTER_LOOT_VERB_NAMES
VERB_NAMES: tuple[str, ...] = UTILITY_VERB_NAMES + POINTER_VERB_NAMES
assert len(VERB_NAMES) == VERB_ACTIONS
VERB_NAME_TO_ID: dict[str, int] = {name: i for i, name in enumerate(VERB_NAMES)}


def attack_slot_verb(slot_idx: int) -> int:
    if slot_idx < 0 or slot_idx >= MAX_MOBS:
        raise ValueError(f"slot_idx must be in 0..{MAX_MOBS - 1}, got {slot_idx}")
    return ATTACK_SLOT_OFFSET + slot_idx


def is_attack_verb(verb_id: int) -> bool:
    return ATTACK_SLOT_OFFSET <= verb_id < LOOT_SLOT_OFFSET


def loot_slot_verb(slot_idx: int) -> int:
    if slot_idx < 0 or slot_idx >= MAX_LOOT:
        raise ValueError(f"loot slot_idx must be in 0..{MAX_LOOT - 1}, got {slot_idx}")
    return LOOT_SLOT_OFFSET + slot_idx


def is_loot_verb(verb_id: int) -> bool:
    return LOOT_SLOT_OFFSET <= verb_id < VERB_ACTIONS


# Disjoint Train / Validation / Locked Final Test seed ranges
TRAIN_SEED_MIN = 0
TRAIN_SEED_MAX = 999_999
VAL_SEED_MIN = 1_000_000
VAL_SEED_MAX = 1_999_999
TEST_SEED_MIN = 2_000_000
TEST_SEED_MAX = 2_999_999

# Stratified evaluation tiers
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
