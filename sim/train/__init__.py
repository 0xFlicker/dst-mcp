"""Local PyTorch training, Behavior Cloning, Vectorized PPO, and Behavior Runner package for dst-ag-sim."""

from __future__ import annotations

# Pinned ABI, dimensions, and schema/engine locks (must match sim/dst-ag-sim/src/{config,ffi}.rs).
FFI_ABI_VERSION = 1
OBS_DIM = 196
CRITIC_EXTRA_DIM = 16
MOVE_ACTIONS = 17
VERB_ACTIONS = 18
EXPECTED_OBS_SCHEMA_HASH = 0x1450_6574_103C_945D
EXPECTED_ENGINE_FINGERPRINT = 0x1313_7FD8_1CC9_68C7

VERB_NAMES = (
    "NONE",
    "ATTACK_AG",
    "ATTACK_NEAREST_BEAK",
    "ATTACK_NEAREST_CRAWLER",
    "EQUIP_HAMBAT",
    "EQUIP_LANTERN",
    "EQUIP_TORCH",
    "DROP_LANTERN",
    "PICKUP_LANTERN",
    "EAT_GLOWBERRY",
    "EAT_BLUECAP",
    "CRAFT_FOOTBALLHAT",
    "CRAFT_TORCH",
    "REFUEL_LANTERN",
    "TOSS_TORCH",
    "PICKUP_TORCH",
    "ATTACK_NEAREST_SPIDER",
    "OPEN_CHEST",
)

OUTCOME_NAMES = (
    "Ongoing",
    "AgKilled",
    "ChestOpened",
    "WilsonDied",
    "Timeout",
)

# Disjoint Train / Validation / Locked Final Test seed ranges (never overlap).
TRAIN_SEED_BASE = 1_000_000
VAL_SEEDS_SPIDERS_ON = tuple(range(10_000, 10_050))
VAL_SEEDS_SPIDERS_OFF = tuple(range(20_000, 20_050))
TEST_SEEDS_SPIDERS_ON = tuple(range(30_000, 30_100))
TEST_SEEDS_SPIDERS_OFF = tuple(range(40_000, 40_100))
