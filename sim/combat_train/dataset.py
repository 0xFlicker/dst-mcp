"""Exact 100% client-visible `CombatFrameObsTracker` for `combat_v2` (`OBS_DIM = 948`, `VERB_ACTIONS = 44`).

Shared single source of truth across:
- Live loopback policy server (`sim/combat_train/serve.py`, `127.0.0.1:8769`)
- Offline `.jsonl` trace parsing & replay parity checks
- Rust `obs.rs` <-> Python parity unit tests (`sim/combat_train/test_combat_train.py`)

Strict visibility & DST Build 768999 parity invariants (`#250`, `#251`, `#252`, `#253`):
- ZERO hidden mob HP, ZERO server cooldowns, ZERO hidden shell/cancel counters, ZERO RNG.
- Abstract weapon, armor, speed-item, and field-craftable summary attributes (`self_state[68]`).
- Dedicated `loot_tokens[8, 12]` (`788..884`) with dropped gear, urgent `meat`/`pigskin`, wanted
  mob drops, fire-danger & mob-contest detection, strictly filtering out live `animal`/`bird` entities.
- DST `Transform:GetRotation()` sign flip: `rot_rad = -math.radians(rot_deg)`.
- Monotonic `state_elapsed` within each of the 10 `UNIFIED_ANIM` states (`unhide`/`emerge` -> `RECOVERY`).
- Explicit `PANFLUTE_IMMUNE_SPECIES` exclusion (`frankenpig` carries `"sleeper"` with `res = inf`!).
- `blue_cap_cooked` (`-3 HP`) strictly excluded from HP heals (`QUICK_HEAL_PREFABS` / `SLOW_HEAL_PREFABS`).
- `build_pre`/`build_loop` masked as busy for verbs (keeping `move_mask` open for emergency dodges).
- `16`-ray `proj > 0` escape-hemisphere clearance so brushing an obstacle never zeros backward rays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from . import (
    AMBIENT_LIGHT_OBS_RANGE,
    ANIM_ATTACK_ACTIVE,
    ANIM_BURROW_OR_TELEPORT,
    ANIM_HIT_FLINCH,
    ANIM_IDLE,
    ANIM_MOVE,
    ANIM_OTHER,
    ANIM_RECOVERY,
    ANIM_SHELL_HIDE,
    ANIM_SLEEP,
    ANIM_WINDUP,
    ATTACK_SLOT_OFFSET,
    ENTITY_OBS_RANGE,
    GLOWBERRY_DURATION_SECS,
    GLOWBERRY_MAX_RADIUS,
    GOAL_DEFEND_ONLY,
    GOAL_ENGAGE_TARGET,
    GOAL_EVADE_AND_ESCAPE,
    GOAL_MODE_TO_ID,
    GOAL_OFFSET,
    HANDS_ROLE_LIGHT,
    HANDS_ROLE_MELEE,
    HANDS_ROLE_SPEED_TOOL,
    HANDS_ROLE_UNARMED,
    HAZARD_FEAT_DIM,
    HAZARD_OFFSET,
    HAZARD_PRIORITY_TIER,
    HAZ_BISHOP_BLAST_FX,
    HAZ_BISHOP_TARGET_FX,
    HAZ_CAMPFIRE_OR_AMBIENT_LIGHT,
    HAZ_DESTRUCTIBLE_OBSTACLE,
    HAZ_DROPPED_GEAR,
    HAZ_DROPPED_LANTERN,
    HAZ_FALLING_DEBRIS,
    HAZ_GROUND_TORCH,
    HAZ_HOUNDFIRE_OR_FIRE,
    HAZ_MONKEY_POOP,
    HAZ_NIGHTMARE_FISSURE,
    HAZ_OTHER_HAZARD,
    HAZ_PERMANENT_BARRIER,
    HAZ_ROOK_CHARGE_LANE,
    HAZ_RUINSNIGHTMARE_HORN,
    HAZ_SPIDERWEB_ZONE,
    HAZ_SPITTER_SPIT,
    HAZ_WATER_OR_POND,
    INTERACT_RANGE,
    LANTERN_MAX_RADIUS,
    LANTERN_MIN_RADIUS,
    LOOT_DROPPED_GEAR,
    LOOT_FEAT_DIM,
    LOOT_INTERACT_RANGE,
    LOOT_OFFSET,
    LOOT_SLOT_OFFSET,
    LOOT_SUPPLY,
    LOOT_URGENT_MEAT_PIGSKIN,
    LOOT_WANTED_MOB_DROP,
    MAX_HAZARDS,
    MAX_LOOT,
    MAX_MOBS,
    MOB_FEAT_DIM,
    MOB_OFFSET,
    MOVE_ACTIONS,
    NUM_RAYS,
    OBS_DIM,
    OBSTACLE_OBS_RANGE,
    PANFLUTE_IMMUNE_SPECIES,
    PANFLUTE_RANGE,
    RAY_FEAT_DIM,
    RAY_MAX_RANGE,
    RAY_OFFSET,
    SELF_OFFSET,
    SPECIES_NAME_TO_ID,
    TORCH_BASE_DURATION_SECS,
    TORCH_BASE_LIGHT_RADIUS,
    TORCH_SKILL_DURATION_SECS,
    TORCH_SKILL_LIGHT_RADIUS,
    V_CRAFT_ARMOR,
    V_CRAFT_TORCH,
    V_CRAFT_WEAPON,
    V_DETACH_HEAD,
    V_DROP_LANTERN,
    V_EAT_GLOWBERRY,
    V_EAT_HEAL_MEAT,
    V_EAT_HEAL_QUICK,
    V_EQUIP_BEST_BODY_ARMOR,
    V_EQUIP_BEST_HEAD_ARMOR,
    V_EQUIP_BEST_WEAPON,
    V_EQUIP_LANTERN,
    V_EQUIP_SPEED_ITEM,
    V_EQUIP_TORCH,
    V_NONE,
    V_PICKUP_LANTERN,
    V_PICKUP_TORCH,
    V_PLAY_PANFLUTE,
    V_REFUEL_LANTERN,
    V_TOSS_TORCH,
    VERB_ACTIONS,
    WILSON_BASE_MELEE_RANGE,
    WILSON_BASE_RUN_SPEED,
    WILSON_MAX_HP,
    WILSON_MAX_HUNGER,
    WILSON_MAX_SANITY,
)

# ---------------------------------------------------------------------------
# Authoritative Build 768999 Item / Weapon / Armor / Loot Lookup Tables (#252)
# ---------------------------------------------------------------------------

# (base_damage, max_swings, walk_speed_mult, ignites, san_drain_per_min, hands_role, range)
WEAPON_STATS: dict[str, tuple[float, int, float, bool, float, int, float]] = {
    "pickaxe":               (27.2,  33, 1.00, False,  0.0, HANDS_ROLE_MELEE,      2.0),
    "goldenpickaxe":         (27.2, 132, 1.00, False,  0.0, HANDS_ROLE_MELEE,      2.0),
    "axe":                   (27.2, 100, 1.00, False,  0.0, HANDS_ROLE_MELEE,      2.0),
    "goldenaxe":             (27.2, 400, 1.00, False,  0.0, HANDS_ROLE_MELEE,      2.0),
    "moonglassaxe":          (34.0, 100, 1.00, False,  0.0, HANDS_ROLE_MELEE,      2.0),
    "multitool_axe_pickaxe": (42.5, 400, 1.00, False,  0.0, HANDS_ROLE_MELEE,      2.0),
    "shovel":                (17.0,  25, 1.00, False,  0.0, HANDS_ROLE_MELEE,      2.0),
    "goldenshovel":          (17.0, 100, 1.00, False,  0.0, HANDS_ROLE_MELEE,      2.0),
    "hammer":                (17.0,  75, 1.00, False,  0.0, HANDS_ROLE_MELEE,      2.0),
    "torch":                 (17.0, 999, 1.00, True,   0.0, HANDS_ROLE_LIGHT,      2.0),
    "lantern":               (10.0, 999, 1.00, False,  0.0, HANDS_ROLE_LIGHT,      2.0),
    "cane":                  (17.0, 999, 1.25, False,  0.0, HANDS_ROLE_SPEED_TOOL, 2.0),
    "orangestaff":           (17.0, 999, 1.25, False,  0.0, HANDS_ROLE_SPEED_TOOL, 2.0),
    "spear":                 (34.0, 150, 1.00, False,  0.0, HANDS_ROLE_MELEE,      2.0),
    "hambat":                (59.5, 999, 1.00, False,  0.0, HANDS_ROLE_MELEE,      2.0),
    "tentaclespike":         (51.0, 100, 1.00, False,  0.0, HANDS_ROLE_MELEE,      2.0),
    "batbat":                (42.5,  75, 1.00, False,  0.0, HANDS_ROLE_MELEE,      2.0),
    "nightsword":            (68.0, 100, 1.00, False, 20.0, HANDS_ROLE_MELEE,      2.0),
    "ruins_bat":             (59.5, 200, 1.10, False,  0.0, HANDS_ROLE_MELEE,      2.0),
}

# (absorb_fraction, max_durability_hp, walk_speed_mult)
HEAD_ARMOR_STATS: dict[str, tuple[float, float, float]] = {
    "footballhat":   (0.80,  315.0, 1.00),
    "slurtlehat":    (0.90,  525.0, 1.00),
    "ruinshat":      (0.90,  840.0, 1.00),
    "wathgrithrhat": (0.80,  525.0, 1.00),
    "beehat":        (0.80, 1050.0, 1.00),
}

BODY_ARMOR_STATS: dict[str, tuple[float, float, float]] = {
    "armorgrass":        (0.60,  157.5, 1.00),
    "armorwood":         (0.80,  315.0, 1.00),
    "armormarble":       (0.95,  735.0, 0.70),
    "armorsnurtleshell": (0.60,  735.0, 1.00),
    "armorruins":        (0.90, 1260.0, 1.00),
}

# `rev 13`: Electric-insulating gear (`inventory:IsInsulated()`), Magiluminescence (`yellowamulet`)
INSULATED_HEAD_PREFABS: frozenset[str] = frozenset({"eyebrellahat"})
INSULATED_BODY_PREFABS: frozenset[str] = frozenset({"raincoat"})
YELLOWAMULET_SPEED_MULT = 1.20
YELLOWAMULET_LIGHT_RADIUS = 2.0

# HP heal foods: `blue_cap_cooked` (-3 HP) is STRICTLY EXCLUDED!
QUICK_HEAL_PREFABS: frozenset[str] = frozenset(
    {"trailmix", "butterflymuffin", "blue_cap", "butterflywings"}
)
SLOW_HEAL_PREFABS: frozenset[str] = frozenset(
    {"perogies", "meat_dried", "smallmeat_dried"}
)
EXCLUDED_HEAL_PREFABS: frozenset[str] = frozenset({"blue_cap_cooked"})

GLOWBERRY_PREFABS: frozenset[str] = frozenset({"wormlight_lesser", "wormlight"})

# FOODTYPE.MEAT non-smallcreature items that trigger bunnyman 8u aggro (NOT hambat!)
MEAT_AGGRO_PREFABS: frozenset[str] = frozenset(
    {
        "meat",
        "cookedmeat",
        "smallmeat",
        "cookedsmallmeat",
        "monstermeat",
        "cookedmonstermeat",
        "drumstick",
        "drumstick_cooked",
        "froglegs",
        "froglegs_cooked",
        "fish",
        "fish_cooked",
        "pondfish",
        "pondeel",
        "eel",
        "eel_cooked",
        "batwing",
        "batwing_cooked",
        "perogies",
        "meat_dried",
        "smallmeat_dried",
        "meatballs",
        "bonestew",
        "baconeggs",
        "honeyham",
        "honeynuggets",
        "kabobs",
        "turkeydinner",
        "surfnturf",
        "bird_egg",
        "bird_egg_cooked",
        "egg",
        "tallbirdegg",
        "tallbirdegg_cooked",
        "tallbirdegg_cracked",
        "trunk_summer",
        "trunk_winter",
        "trunk_cooked",
    }
)

# Ground drops that hungry/thieving mobs can eat or steal (#252)
MOB_EDIBLE_LOOT_PREFABS: frozenset[str] = MEAT_AGGRO_PREFABS | frozenset(
    {
        "carrot",
        "cave_banana",
        "honey",
        "berries",
        "berries_juicy",
        "red_cap",
        "green_cap",
        "blue_cap",
        "trailmix",
    }
)

# Live ambient critters that must NEVER enter loot/dropped-gear tokens (#251 R1 robin bug!)
LIVE_ANIMAL_EXCLUDE_PREFABS: frozenset[str] = frozenset(
    {
        "robin",
        "robin_winter",
        "crow",
        "canary",
        "puffin",
        "rabbit",
        "mole",
        "butterfly",
        "fireflies",
        "mosquito",
        "chester",
        "hutch",
    }
)

DEFAULT_URGENT_LOOT_PREFABS: frozenset[str] = frozenset({"meat", "pigskin"})

AXE_PREFABS: frozenset[str] = frozenset({"axe", "goldenaxe", "moonglassaxe"})
PICKAXE_PREFABS: frozenset[str] = frozenset(
    {"pickaxe", "goldenpickaxe", "multitool_axe_pickaxe"}
)
BACKPACK_PREFABS: frozenset[str] = frozenset(
    {"backpack", "piggyback", "krampus_sack", "icepack", "seedpouch", "spicepack"}
)
DROPPED_GEAR_PREFABS: frozenset[str] = frozenset(
    {
        "footballhat",
        "slurtlehat",
        "ruinshat",
        "wathgrithrhat",
        "armorgrass",
        "armorwood",
        "armormarble",
        "armorsnurtleshell",
        "armorruins",
        "hambat",
        "spear",
        "axe",
        "goldenaxe",
        "moonglassaxe",
        "pickaxe",
        "goldenpickaxe",
        "multitool_axe_pickaxe",
        "shovel",
        "hammer",
        "cane",
        "tentaclespike",
        "batbat",
        "nightsword",
        "ruins_bat",
        "panflute",
        "backpack",
        "piggyback",
        "krampus_sack",
        "icepack",
        "perogies",
        "trailmix",
        "butterflymuffin",
        "blue_cap",
        "meat_dried",
        "lightbulb",
    }
)

SUPPLY_LOOT_PREFABS: frozenset[str] = frozenset(
    {
        "twigs",
        "cutgrass",
        "flint",
        "rocks",
        "goldnugget",
        "log",
        "rope",
        "boards",
        "cutstone",
        "lightbulb",
        "wormlight",
        "wormlight_lesser",
    }
)

# Unified animation table
RAW_ANIM_TO_UNIFIED: dict[str, int] = {
    # 0: IDLE
    "idle": ANIM_IDLE,
    "idle_loop": ANIM_IDLE,
    "idle_angry": ANIM_IDLE,
    "were_idle_loop": ANIM_IDLE,
    "halloween_idle_loop": ANIM_IDLE,
    "idle_flight_loop": ANIM_IDLE,
    "idle_blink": ANIM_IDLE,
    "hungry": ANIM_IDLE,
    "pollinate": ANIM_IDLE,
    "land": ANIM_IDLE,
    "take_off": ANIM_IDLE,
    "bleet": ANIM_IDLE,
    # 1: MOVE
    "walk": ANIM_MOVE,
    "walk_pre": ANIM_MOVE,
    "walk_loop": ANIM_MOVE,
    "walk_pst": ANIM_MOVE,
    "run_pre": ANIM_MOVE,
    "run_loop": ANIM_MOVE,
    "run_pst": ANIM_MOVE,
    "run2_pst": ANIM_MOVE,
    "were_walk_pre": ANIM_MOVE,
    "were_walk_loop": ANIM_MOVE,
    "were_walk_pst": ANIM_MOVE,
    "were_run_pre": ANIM_MOVE,
    "were_run_loop": ANIM_MOVE,
    "were_run_pst": ANIM_MOVE,
    "halloween_walk_pre": ANIM_MOVE,
    "halloween_walk_loop": ANIM_MOVE,
    "halloween_walk_pst": ANIM_MOVE,
    "halloween_run_pre": ANIM_MOVE,
    "halloween_run_loop": ANIM_MOVE,
    "halloween_run_pst": ANIM_MOVE,
    "jump_pre": ANIM_MOVE,
    "jump": ANIM_MOVE,
    "jump_loop": ANIM_MOVE,
    "jump_pst": ANIM_MOVE,
    "fly_loop": ANIM_MOVE,
    "flight_cycle": ANIM_MOVE,
    "roll_pre": ANIM_MOVE,
    "roll_loop": ANIM_MOVE,
    "roll_pst": ANIM_MOVE,
    # 2: WINDUP
    "atk_pre": ANIM_WINDUP,
    "atk_walk_pre": ANIM_WINDUP,
    "were_atk_pre": ANIM_WINDUP,
    "atk2_pre": ANIM_WINDUP,
    "atk2_loop": ANIM_WINDUP,
    "paw_loop": ANIM_WINDUP,
    # 3: ATTACK_ACTIVE
    "atk": ANIM_ATTACK_ACTIVE,
    "attack": ANIM_ATTACK_ACTIVE,
    "bite": ANIM_ATTACK_ACTIVE,
    "were_atk": ANIM_ATTACK_ACTIVE,
    "warrior_atk": ANIM_ATTACK_ACTIVE,
    "spit": ANIM_ATTACK_ACTIVE,
    "throw": ANIM_ATTACK_ACTIVE,
    "headslurp": ANIM_ATTACK_ACTIVE,
    "lunge": ANIM_ATTACK_ACTIVE,
    # 4: RECOVERY (includes unhide & emerge at 0% DR!)
    "were_atk_pst": ANIM_RECOVERY,
    "halloween_atk_pst": ANIM_RECOVERY,
    "atk_pst": ANIM_RECOVERY,
    "atk2_pst": ANIM_RECOVERY,
    "atk_collide": ANIM_RECOVERY,
    "atk_skid": ANIM_RECOVERY,
    "headslurpmiss": ANIM_RECOVERY,
    "taunt": ANIM_RECOVERY,
    "taunt_pre": ANIM_RECOVERY,
    "taunt_pst": ANIM_RECOVERY,
    "trans": ANIM_RECOVERY,
    "howl": ANIM_RECOVERY,
    "bark": ANIM_RECOVERY,
    "burp": ANIM_RECOVERY,
    "eat": ANIM_RECOVERY,
    "eat_pre": ANIM_RECOVERY,
    "eat_pst": ANIM_RECOVERY,
    "eat_none": ANIM_OTHER,
    "pickup": ANIM_OTHER,
    "drop": ANIM_OTHER,
    "unhide": ANIM_RECOVERY,
    "emerge": ANIM_RECOVERY,
    "enter": ANIM_RECOVERY,
    "transform_pig_were": ANIM_RECOVERY,
    "transform_were_pig": ANIM_RECOVERY,
    "mating_taunt1": ANIM_RECOVERY,
    "mating_taunt2": ANIM_RECOVERY,
    "bellow": ANIM_RECOVERY,
    # 5: HIT_FLINCH
    "hit": ANIM_HIT_FLINCH,
    "hit_out": ANIM_HIT_FLINCH,
    "stun_pre": ANIM_HIT_FLINCH,
    "stun_loop": ANIM_HIT_FLINCH,
    "stun_hit": ANIM_HIT_FLINCH,
    "stun_pst": ANIM_HIT_FLINCH,
    "shock_to_stun": ANIM_HIT_FLINCH,
    "shock": ANIM_HIT_FLINCH,
    "shock_pst": ANIM_HIT_FLINCH,
    "stunned_pre": ANIM_HIT_FLINCH,
    "stunned_loop": ANIM_HIT_FLINCH,
    "stunned_pst": ANIM_HIT_FLINCH,
    # 6: SLEEP
    "sleep_pre": ANIM_SLEEP,
    "sleep_loop": ANIM_SLEEP,
    "sleep_pst": ANIM_SLEEP,
    # 7: SHELL_HIDE
    "hide": ANIM_SHELL_HIDE,
    "hide_pre": ANIM_SHELL_HIDE,
    "hide_loop": ANIM_SHELL_HIDE,
    "hit_shield": ANIM_SHELL_HIDE,
    # 8: BURROW_OR_TELEPORT
    "mound": ANIM_BURROW_OR_TELEPORT,
    "mound_idle": ANIM_BURROW_OR_TELEPORT,
    "mound_out": ANIM_BURROW_OR_TELEPORT,
    "dirt_idle": ANIM_BURROW_OR_TELEPORT,
    "dirt_move": ANIM_BURROW_OR_TELEPORT,
    "lure_enter": ANIM_BURROW_OR_TELEPORT,
    "lure_loop": ANIM_BURROW_OR_TELEPORT,
    "lure_exit": ANIM_BURROW_OR_TELEPORT,
    "idle_under": ANIM_BURROW_OR_TELEPORT,
    "exit": ANIM_BURROW_OR_TELEPORT,
    "disappear": ANIM_BURROW_OR_TELEPORT,
    "appear": ANIM_BURROW_OR_TELEPORT,
    # 9: OTHER
    "death": ANIM_OTHER,
    "death_2": ANIM_OTHER,
    "action": ANIM_OTHER,
    "peek": ANIM_OTHER,
    "make_molehill": ANIM_OTHER,
    "ruinsrespawn": ANIM_OTHER,
}

# Hazard prefab -> (kind_id, default_radius, is_damaging, is_light_source, is_destructible)
HAZARD_PREFAB_TABLE: dict[str, tuple[int, float, bool, bool, bool]] = {
    "spider_web_spit": (HAZ_SPITTER_SPIT, 1.5, True, False, False),
    "spider_web_spit_acidinfused": (HAZ_SPITTER_SPIT, 1.5, True, False, False),
    "spitter_spit": (HAZ_SPITTER_SPIT, 1.5, True, False, False),
    "spider_spitter_projectile": (HAZ_SPITTER_SPIT, 1.5, True, False, False),
    "monkeyprojectile": (HAZ_MONKEY_POOP, 2.0, True, False, False),
    "ruinsnightmare_horn_attack": (HAZ_RUINSNIGHTMARE_HORN, 1.75, True, False, False),
    "bishop_targeting_fx": (HAZ_BISHOP_TARGET_FX, 2.5, True, False, False),
    "bishop_charge2_fx": (HAZ_BISHOP_BLAST_FX, 2.5, True, True, False),
    "rook_charge_lane": (HAZ_ROOK_CHARGE_LANE, 2.5, True, False, False),
    "houndfire": (HAZ_HOUNDFIRE_OR_FIRE, 3.0, True, True, False),
    "fire": (HAZ_HOUNDFIRE_OR_FIRE, 3.0, True, True, False),
    "warningshadow": (HAZ_FALLING_DEBRIS, 2.0, True, False, False),
    "cavein_debris": (HAZ_FALLING_DEBRIS, 2.0, True, False, False),
    "cavein_boulder": (HAZ_FALLING_DEBRIS, 2.0, True, False, False),
    "fissure": (HAZ_NIGHTMARE_FISSURE, 5.0, False, True, False),
    "fissure_lower": (HAZ_NIGHTMARE_FISSURE, 5.0, False, True, False),
    "nightmarefissure": (HAZ_NIGHTMARE_FISSURE, 5.0, False, True, False),
    "nightmarelight": (HAZ_NIGHTMARE_FISSURE, 6.0, False, True, False),
    "spiderden": (HAZ_SPIDERWEB_ZONE, 5.0, False, False, True),
    "spiderden_2": (HAZ_SPIDERWEB_ZONE, 9.0, False, False, True),
    "spiderden_3": (HAZ_SPIDERWEB_ZONE, 9.0, False, False, True),
    "spiderhole": (HAZ_SPIDERWEB_ZONE, 5.0, False, False, False),
    "dropperweb": (HAZ_SPIDERWEB_ZONE, 2.5, False, False, False),
    "web_zone": (HAZ_SPIDERWEB_ZONE, 4.0, False, False, False),
    "lantern": (HAZ_DROPPED_LANTERN, 4.0, False, True, False),
    "torch": (HAZ_GROUND_TORCH, 5.0, False, True, False),
    "campfire": (HAZ_CAMPFIRE_OR_AMBIENT_LIGHT, 4.0, False, True, False),
    "firepit": (HAZ_CAMPFIRE_OR_AMBIENT_LIGHT, 4.0, False, True, False),
    "pigtorch": (HAZ_CAMPFIRE_OR_AMBIENT_LIGHT, 4.0, False, True, True),
    "flower_cave": (HAZ_CAMPFIRE_OR_AMBIENT_LIGHT, 3.0, False, True, False),
    "flower_cave_double": (HAZ_CAMPFIRE_OR_AMBIENT_LIGHT, 3.5, False, True, False),
    "flower_cave_triple": (HAZ_CAMPFIRE_OR_AMBIENT_LIGHT, 4.0, False, True, False),
    "mushtree_tall": (HAZ_CAMPFIRE_OR_AMBIENT_LIGHT, 2.5, False, True, True),
    "mushtree_medium": (HAZ_CAMPFIRE_OR_AMBIENT_LIGHT, 2.5, False, True, True),
    "mushtree_small": (HAZ_CAMPFIRE_OR_AMBIENT_LIGHT, 2.5, False, True, True),
    "wormlight_plant": (HAZ_CAMPFIRE_OR_AMBIENT_LIGHT, 2.5, False, True, False),
    "cavelight": (HAZ_CAMPFIRE_OR_AMBIENT_LIGHT, 5.0, False, True, False),
    "cavelight_small": (HAZ_CAMPFIRE_OR_AMBIENT_LIGHT, 3.5, False, True, False),
    "cavelight_tiny": (HAZ_CAMPFIRE_OR_AMBIENT_LIGHT, 2.0, False, True, False),
    "lava_pond": (HAZ_WATER_OR_POND, 3.0, False, True, False),
    "pond": (HAZ_WATER_OR_POND, 2.5, False, False, False),
    "pond_mos": (HAZ_WATER_OR_POND, 2.5, False, False, False),
    "pond_cave": (HAZ_WATER_OR_POND, 2.5, False, False, False),
    "oasislake": (HAZ_WATER_OR_POND, 4.0, False, False, False),
    "pillar_ruins": (HAZ_PERMANENT_BARRIER, 2.35, False, False, False),
    "pillar_cave": (HAZ_PERMANENT_BARRIER, 2.35, False, False, False),
    "pillar_cave_rock": (HAZ_PERMANENT_BARRIER, 2.35, False, False, False),
    "pillar_cave_flintless": (HAZ_PERMANENT_BARRIER, 2.35, False, False, False),
    "pillar_atrium": (HAZ_PERMANENT_BARRIER, 2.35, False, False, False),
    "tentacle_pillar": (HAZ_PERMANENT_BARRIER, 2.0, False, False, False),
    "tentacle_pillar_hole": (HAZ_PERMANENT_BARRIER, 2.0, False, False, False),
    "pigking": (HAZ_PERMANENT_BARRIER, 2.5, False, False, False),
    "ancient_altar": (HAZ_PERMANENT_BARRIER, 1.5, False, False, False),
    "ancient_altar_broken": (HAZ_PERMANENT_BARRIER, 1.5, False, False, False),
    "sacred_chest": (HAZ_PERMANENT_BARRIER, 1.2, False, False, False),
}


# ---------------------------------------------------------------------------
# Pure Helper Functions (Species, Anim, Weapons/Armor, Heals, 16-Ray `proj > 0`)
# ---------------------------------------------------------------------------


def _tag_set(ent: dict[str, Any]) -> set[str]:
    raw = ent.get("tags")
    if isinstance(raw, (list, tuple, set)):
        return {str(x).lower() for x in raw}
    return set()


def detect_species_id(
    prefab: str,
    ent: Optional[dict[str, Any]] = None,
    player_san: float = WILSON_MAX_SANITY,
) -> int:
    """Resolve canonical `SPECIES_ID` (`0..=41`) purely from client-visible prefab/tags/build/sanity."""
    p = str(prefab or "").strip().lower()
    e = ent or {}
    tags = _tag_set(e)

    if p == "pigman":
        if bool(e.get("monster")) or bool(e.get("frankenpig")) or ("monster" in tags):
            return SPECIES_NAME_TO_ID["frankenpig"]
        if bool(e.get("werepig")) or ("werepig" in tags):
            return SPECIES_NAME_TO_ID["werepig"]
        return SPECIES_NAME_TO_ID["pigman"]
    if p == "pigguard":
        return SPECIES_NAME_TO_ID["pigman"]
    if p == "bunnyman":
        if bool(e.get("beardlord")) or ("beardlord" in tags) or float(player_san) <= 80.0:
            return SPECIES_NAME_TO_ID["bunnyman_beardlord"]
        return SPECIES_NAME_TO_ID["bunnyman"]
    if p == "monkey":
        if bool(e.get("nightmare")) or ("nightmare" in tags) or bool(e.get("variant")):
            return SPECIES_NAME_TO_ID["monkey_nightmare"]
        return SPECIES_NAME_TO_ID["monkey_normal"]
    if p == "mermguard":
        return SPECIES_NAME_TO_ID["merm"]
    if p == "lightninggoat":
        build = str(e.get("build") or "").strip().lower()
        if (
            bool(e.get("charged"))
            or ("charged" in tags)
            or bool(e.get("variant"))
            or build == "lightning_goat_shocked_build"
            or ("electricdamageimmune" in tags)
            or bool(e.get("electricdamageimmune"))
        ):
            return SPECIES_NAME_TO_ID["lightninggoat_charged"]
        return SPECIES_NAME_TO_ID["lightninggoat"]
    if p in SPECIES_NAME_TO_ID:
        return SPECIES_NAME_TO_ID[p]
    return SPECIES_NAME_TO_ID["unknown_other"]


def is_panflute_susceptible(species_id: int, ent: Optional[dict[str, Any]] = None) -> bool:
    """Exact DST Build 768999 Pan Flute susceptibility check (`frankenpig` excluded!)."""
    if species_id in PANFLUTE_IMMUNE_SPECIES:
        return False
    if ent is not None:
        tags = _tag_set(ent)
        if bool(ent.get("invisible")) or ("invisible" in tags):
            return False
        if bool(ent.get("vampire_bunny")) or ("vampire_bunny" in tags):
            return False
        if species_id in (
            SPECIES_NAME_TO_ID["bunnyman"],
            SPECIES_NAME_TO_ID["bunnyman_beardlord"],
        ) and (bool(ent.get("monster")) or ("monster" in tags)):
            return False
        if species_id == SPECIES_NAME_TO_ID["unknown_other"]:
            if ent.get("sleeper") is False:
                return False
    return True


def map_unified_anim(
    anim_name: str,
    species_id: int,
    ent: Optional[dict[str, Any]] = None,
) -> int:
    """Map raw client anim + replicated tags to `UNIFIED_ANIM` (`0..=9`)."""
    a = str(anim_name or "").strip().lower()
    e = ent or {}
    tags = _tag_set(e)

    invisible = bool(e.get("invisible")) or ("invisible" in tags)
    noattack = bool(e.get("noattack")) or ("noattack" in tags)
    hiding = bool(e.get("hiding")) or ("hiding" in tags) or bool(e.get("shell")) or ("shell" in tags)
    sleeping = bool(e.get("sleeping")) or ("sleeping" in tags)
    is_stun_anim = a in ("stun_pre", "stun_loop", "stun_hit", "stun_pst", "shock_to_stun") or a.startswith("stun")

    if (invisible and a != "atk_pre") or (
        species_id == SPECIES_NAME_TO_ID["mole"] and noattack and not is_stun_anim
    ):
        return ANIM_BURROW_OR_TELEPORT
    if a in ("unhide", "emerge"):
        return ANIM_RECOVERY
    if hiding or a in ("hide", "hide_pre", "hide_loop", "hit_shield"):
        return ANIM_SHELL_HIDE
    if sleeping or a in ("sleep_pre", "sleep_loop", "sleep_pst"):
        return ANIM_SLEEP
    if a in RAW_ANIM_TO_UNIFIED:
        return RAW_ANIM_TO_UNIFIED[a]
    if a.startswith(("walk_", "run_", "were_walk_", "were_run_", "halloween_walk_", "halloween_run_", "roll_")):
        return ANIM_MOVE
    if a.startswith("sleep_"):
        return ANIM_SLEEP
    if a.startswith("stun"):
        return ANIM_HIT_FLINCH
    return ANIM_OTHER


def weapon_attributes(
    prefab: Optional[str],
    pct: float = 1.0,
) -> tuple[float, float, int, float, bool, float, int, float]:
    """Return `(dmg, uses_pct, hits_rem, speed_mult, ignites, san_drain_per_min, role, melee_range)`."""
    p = str(prefab or "").strip().lower()
    u = max(0.0, min(1.0, float(pct)))
    if not p:
        return (10.0, 1.0, 999, 1.0, False, 0.0, HANDS_ROLE_UNARMED, WILSON_BASE_MELEE_RANGE)
    if p in WEAPON_STATS:
        base_dmg, max_hits, spd, ign, san_d, role, rng = WEAPON_STATS[p]
        if p == "hambat":
            dmg = 59.5 * (0.5 + 0.5 * u)
            hits_rem = 999
        elif max_hits >= 999:
            dmg = base_dmg
            hits_rem = 999
        else:
            dmg = base_dmg
            hits_rem = max(1, int(round(max_hits * u))) if u > 0.0 else 0
        return (dmg, u, hits_rem, spd, ign, san_d, role, rng)
    return (10.0, u, 999, 1.0, False, 0.0, HANDS_ROLE_UNARMED, WILSON_BASE_MELEE_RANGE)


def weapon_damage(prefab: Optional[str], freshness_or_pct: float = 1.0) -> float:
    """Exact Wilson raw weapon damage across the full Build 768999 roster."""
    return weapon_attributes(prefab, freshness_or_pct)[0]


def hands_role_index(prefab: Optional[str]) -> int:
    """Map equipped hands prefab -> `hands_role_onehot[4]` (`0=unarmed, 1=melee, 2=light, 3=speed_tool`)."""
    return weapon_attributes(prefab, 1.0)[6]


def head_armor_absorb(prefab: Optional[str]) -> float:
    p = str(prefab or "").strip().lower()
    return HEAD_ARMOR_STATS[p][0] if p in HEAD_ARMOR_STATS else 0.0


def body_armor_stats(prefab: Optional[str]) -> tuple[float, float, float]:
    p = str(prefab or "").strip().lower()
    return BODY_ARMOR_STATS.get(p, (0.0, 0.0, 1.0))


def count_heal_items(items: Sequence[dict[str, Any]] | dict[str, int]) -> tuple[int, int]:
    """Count `(quick_heal_cnt, slow_heal_cnt)` from inventory items, strictly excluding `blue_cap_cooked`!"""
    q_cnt = 0
    s_cnt = 0
    if isinstance(items, dict):
        for pref, cnt in items.items():
            p = str(pref).strip().lower()
            n = max(0, int(cnt or 0))
            if p in EXCLUDED_HEAL_PREFABS:
                continue
            if p in QUICK_HEAL_PREFABS:
                q_cnt += n
            elif p in SLOW_HEAL_PREFABS:
                s_cnt += n
        return q_cnt, s_cnt
    for it in items:
        if not isinstance(it, dict):
            continue
        p = str(it.get("prefab") or "").strip().lower()
        if p in EXCLUDED_HEAL_PREFABS:
            continue
        fresh = it.get("fresh")
        if fresh is None:
            fresh = it.get("perish")
        if fresh is None:
            fresh = it.get("perish_percent")
        if fresh is None:
            fresh = it.get("pct")
        if fresh is not None and float(fresh) < 0.20:
            continue
        raw_cnt = it.get("count") if it.get("count") is not None else it.get("stacksize")
        n = max(0, int(1 if raw_cnt is None else raw_cnt))
        if p in QUICK_HEAL_PREFABS:
            q_cnt += n
        elif p in SLOW_HEAL_PREFABS:
            s_cnt += n
    return q_cnt, s_cnt


def detect_carrying_meat(items: Sequence[dict[str, Any]] | dict[str, int]) -> bool:
    """Detect whether inventory holds any FOODTYPE.MEAT item triggering bunnyman 8u aggro (NOT hambat)."""
    if isinstance(items, dict):
        return any(
            str(pref).strip().lower() in MEAT_AGGRO_PREFABS and int(cnt or 0) > 0
            for pref, cnt in items.items()
        )
    for it in items:
        if not isinstance(it, dict):
            continue
        p = str(it.get("prefab") or "").strip().lower()
        n = int(it.get("count", it.get("stacksize", 1)) or 0)
        if n > 0 and p in MEAT_AGGRO_PREFABS:
            return True
    return False


def classify_hazard(ent: dict[str, Any]) -> tuple[int, float, bool, bool, bool]:
    """Classify a hazard/light/obstacle dict -> `(kind_id, radius, is_damaging, is_light, is_destructible)`."""
    if ent.get("kind_id") is not None:
        kid = max(0, min(17, int(ent["kind_id"])))
        raw_r = ent.get("r") if ent.get("r") is not None else ent.get("radius")
        r = float(1.5 if raw_r is None else raw_r)
        dmg = bool(ent.get("is_damaging", kid <= 7))
        lgt = bool(ent.get("is_light_source", kid in (6, 8, 10, 11, 12)))
        dst = bool(ent.get("is_destructible", kid == HAZ_DESTRUCTIBLE_OBSTACLE))
        return kid, r, dmg, lgt, dst

    pref = str(ent.get("prefab") or "").strip().lower()
    if pref in HAZARD_PREFAB_TABLE:
        kid, def_r, dmg, lgt, dst = HAZARD_PREFAB_TABLE[pref]
        raw_r = ent.get("r") if ent.get("r") is not None else ent.get("radius")
        r = float(raw_r) if raw_r is not None else def_r
        if pref.startswith("flower_cave") and raw_r is not None:
            r = max(0.0, float(raw_r) * 0.75 - 0.5)
        if ent.get("is_damaging") is not None:
            dmg = bool(ent["is_damaging"])
        if ent.get("is_destructible") is not None:
            dst = bool(ent["is_destructible"])
        if ent.get("is_light_source") is not None:
            lgt = bool(ent["is_light_source"])
        return kid, r, dmg, lgt, dst

    if (
        pref in DROPPED_GEAR_PREFABS
        or bool(ent.get("is_dropped_gear") or ent.get("dropped_gear") or ent.get("stolen"))
    ):
        return HAZ_DROPPED_GEAR, float(ent.get("r", 0.5) or 0.5), False, False, False

    if pref.startswith(("spiderden", "dropperweb")):
        dst = pref.startswith("spiderden")
        if ent.get("is_destructible") is not None:
            dst = bool(ent["is_destructible"])
        return HAZ_SPIDERWEB_ZONE, float(ent.get("r", 2.5 if pref.startswith("dropperweb") else 5.0) or 5.0), False, False, dst
    if pref.startswith("flower_cave"):
        raw_r = float(ent.get("r", 3.5) or 3.5)
        return HAZ_CAMPFIRE_OR_AMBIENT_LIGHT, max(0.0, raw_r * 0.75 - 0.5), False, True, False
    if bool(ent.get("is_water")) or pref.startswith(("pond", "grotto_pool")):
        return HAZ_WATER_OR_POND, float(ent.get("r", 2.5) or 2.5), False, False, False
    if pref.startswith(("pillar_", "statue", "ruins_statue", "wall_")):
        dst = pref.startswith(("statue", "ruins_statue", "wall_"))
        kid = HAZ_DESTRUCTIBLE_OBSTACLE if dst else HAZ_PERMANENT_BARRIER
        return kid, float(ent.get("r", 1.2) or 1.2), False, False, dst
    if pref.startswith((
        "evergreen", "deciduoustree", "twiggytree", "marsh_tree",
        "rock", "stalagmite", "boulder", "gravestone", "ruins_rubble_",
        "pighouse", "rabbithouse", "mermhouse", "beehive", "wasphive",
    )):
        return HAZ_DESTRUCTIBLE_OBSTACLE, float(ent.get("r", 1.0) or 1.0), False, False, True
    if bool(ent.get("is_destructible") or ent.get("destructible")):
        return HAZ_DESTRUCTIBLE_OBSTACLE, float(ent.get("r", 1.0) or 1.0), False, False, True
    if bool(ent.get("is_permanent_barrier") or ent.get("barrier") or ent.get("permanent_barrier")):
        return HAZ_PERMANENT_BARRIER, float(ent.get("r", 1.5) or 1.5), False, False, False

    return HAZ_OTHER_HAZARD, float(ent.get("r", 1.0) or 1.0), bool(ent.get("is_damaging", False)), bool(ent.get("is_light_source", False)), False


def compute_rays_16(
    px: float,
    pz: float,
    solid_obstacles: Sequence[tuple[float, float, float]] = (),
    web_zones: Sequence[tuple[float, float, float]] = (),
    lights: Sequence[tuple[float, float, float]] = (),
    *,
    passable_fn: Optional[Callable[[float, float], bool]] = None,
    road_fn: Optional[Callable[[float, float], bool]] = None,
    on_web_now: bool = False,
    always_lit: bool = True,
) -> np.ndarray:
    """Compute `[16, 4]` compass rays aligned 1:1 with `move_17` dirs `1..=16` (`proj > 0` invariant)."""
    out = np.zeros((NUM_RAYS, RAY_FEAT_DIM), dtype=np.float32)
    for i in range(NUM_RAYS):
        ang = i * (math.tau / NUM_RAYS)
        ux = math.cos(ang)
        uz = math.sin(ang)

        best_clr = RAY_MAX_RANGE
        if passable_fn is not None:
            for step in range(1, 41):
                d = step * 0.5
                if not passable_fn(px + ux * d, pz + uz * d):
                    lo, hi = d - 0.5, d
                    for _ in range(2):
                        mid = 0.5 * (lo + hi)
                        if passable_fn(px + ux * mid, pz + uz * mid):
                            lo = mid
                        else:
                            hi = mid
                    best_clr = lo
                    break

        for ox, oz, orad in solid_obstacles:
            eff_r = float(orad) + 0.5
            rx = ox - px
            rz = oz - pz
            proj = rx * ux + rz * uz
            if proj > 0.0 and proj - eff_r < best_clr:
                perp2 = (rx * rx + rz * rz) - proj * proj
                if perp2 < eff_r * eff_r:
                    half = math.sqrt(max(0.0, eff_r * eff_r - perp2))
                    hit = max(0.0, proj - half)
                    if hit < best_clr:
                        best_clr = hit

        web_clr = 0.0 if on_web_now else RAY_MAX_RANGE
        if web_clr > 0.0 and web_zones:
            for wx, wz, wr in web_zones:
                rx = wx - px
                rz = wz - pz
                dist2 = rx * rx + rz * rz
                if dist2 <= wr * wr:
                    web_clr = 0.0
                    break
                proj = rx * ux + rz * uz
                if proj > 0.0 and proj - wr < web_clr:
                    perp2 = dist2 - proj * proj
                    if perp2 < wr * wr:
                        hit = max(0.0, proj - math.sqrt(max(0.0, wr * wr - perp2)))
                        if hit < web_clr:
                            web_clr = hit

        if always_lit:
            light_cov = 1.0
        else:
            span = min(8.0, best_clr)
            if span <= 1e-4:
                light_cov = 1.0 if any(math.hypot(px - lx, pz - lz) <= lr for lx, lz, lr in lights) else 0.0
            else:
                n_samples = 8
                lit_cnt = 0
                for s in range(n_samples):
                    d = span * (s + 1) / float(n_samples)
                    sx, sz = px + ux * d, pz + uz * d
                    if any(math.hypot(sx - lx, sz - lz) <= lr for lx, lz, lr in lights):
                        lit_cnt += 1
                light_cov = lit_cnt / float(n_samples)

        road_ahead = 0.0
        if road_fn is not None and best_clr >= 1.0:
            hi_r = min(6.0, best_clr)
            for d in (1.0, 2.0, 3.5, 5.0, hi_r):
                if d <= hi_r and road_fn(px + ux * d, pz + uz * d):
                    road_ahead = 1.0
                    break

        out[i, 0] = max(0.0, min(1.0, best_clr / RAY_MAX_RANGE))
        out[i, 1] = max(0.0, min(1.0, web_clr / RAY_MAX_RANGE))
        out[i, 2] = max(0.0, min(1.0, light_cov))
        out[i, 3] = road_ahead
    return out


def _parse_live_rays16(p: dict[str, Any]) -> Optional[np.ndarray]:
    raw = p.get("rays16")
    if raw is None:
        raw = p.get("clr16")
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float32)
    except Exception:
        return None
    if arr.shape == (NUM_RAYS, RAY_FEAT_DIM):
        if np.all(np.isfinite(arr)):
            return np.clip(arr, 0.0, 1.0)
        return None
    if arr.shape == (NUM_RAYS * RAY_FEAT_DIM,):
        if np.all(np.isfinite(arr)):
            return np.clip(arr.reshape(NUM_RAYS, RAY_FEAT_DIM), 0.0, 1.0)
        return None
    if arr.shape == (NUM_RAYS,):
        if np.all(np.isfinite(arr)):
            out = np.zeros((NUM_RAYS, RAY_FEAT_DIM), dtype=np.float32)
            out[:, 0] = np.clip(arr, 0.0, 1.0)
            out[:, 1] = 1.0
            out[:, 2] = 1.0
            return out
    return None


def _guid_sort_key(guid: str) -> tuple[int, int, str]:
    s = str(guid or "")
    if s.isdigit():
        return (0, int(s), s)
    return (1, 0, s)


def _is_valid_torch_toss_confirm(raw_busy: bool, p_anim: str) -> bool:
    return bool(raw_busy) and p_anim not in ("hit", "build_pre", "build_loop", "quick_eat", "eat")


def map_combat_rpc_to_verb(rpc: dict[str, Any]) -> int:
    name = rpc.get("rpc")
    act = rpc.get("action")
    item = rpc.get("item") or {}
    item_prefab = str(item.get("prefab") or "").lower() if isinstance(item, dict) else ""
    tgt = rpc.get("target") or {}
    tgt_prefab = str(tgt.get("prefab") or "").lower() if isinstance(tgt, dict) else ""
    recipe = str(rpc.get("recipe") or "").lower()

    if name == "UseItemFromInvTile":
        if act == "EAT" and item_prefab in GLOWBERRY_PREFABS:
            return V_EAT_GLOWBERRY
        if act == "PLAY" and item_prefab == "panflute":
            return V_PLAY_PANFLUTE
    if name == "RightClick" and act == "TOSS":
        return V_TOSS_TORCH
    if name in ("ActionButton", "LeftClick") and act == "PICKUP" and tgt_prefab == "torch":
        return V_PICKUP_TORCH
    if name == "MakeRecipeFromMenu" and recipe == "torch":
        return V_CRAFT_TORCH
    return V_NONE


# ---------------------------------------------------------------------------
# Stateful Client-Visible Frame -> Observation & Mask Tracker (`combat_v2`)
# ---------------------------------------------------------------------------


@dataclass
class CombatFrameObsResult:
    obs: np.ndarray                                            # float32 [948]
    move_mask: np.ndarray                                      # uint8   [17]
    verb_mask: np.ndarray                                      # uint8   [44]
    slot_guids: list[Optional[str]]                            # len 16: mob GUIDs (`ATTACK_SLOT_0..15`)
    slot_species: list[int]                                    # len 16: mob species_id (-1 if empty)
    px: float
    pz: float
    mode_id: int
    recorded_torches: list[dict[str, Any]]
    loot_guids: list[Optional[str]] = field(default_factory=lambda: [None] * MAX_LOOT)
    loot_prefabs: list[Optional[str]] = field(default_factory=lambda: [None] * MAX_LOOT)
    loot_kinds: list[int] = field(default_factory=lambda: [-1] * MAX_LOOT)
    loot_urgent: list[bool] = field(default_factory=lambda: [False] * MAX_LOOT)
    loot_wanted: list[bool] = field(default_factory=lambda: [False] * MAX_LOOT)
    hazard_kinds: list[int] = field(default_factory=lambda: [-1] * MAX_HAZARDS)
    timestamp: float = 0.0


class CombatFrameObsTracker:
    """Single-source-of-truth 100% client-visible `combat_v2` (`OBS_DIM = 948`, `VERB = 44`) extractor."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.prev_t: Optional[float] = None
        self.prev_px: Optional[float] = None
        self.prev_pz: Optional[float] = None
        self.dark_elapsed: float = 0.0
        self.swing_elapsed: float = 0.0
        self.prev_attacking: bool = False
        self.glow_rem: float = 0.0
        self.cold_chill_until_t: float = -99.0

        # RPC confirmation timers
        self.pending_glow_eat_until_t: float = -99.0
        self.pending_glow_is_full: bool = False
        self.pending_toss: Optional[tuple[float, float, float, bool]] = None
        self.pending_pickup_torch_until_t: float = -99.0
        self.pending_craft_torch_until_t: float = -99.0
        self.prev_glow_cnt: Optional[int] = None
        self.prev_torch_cnt: Optional[int] = None
        self.ground_torches: list[dict[str, Any]] = []

        # Per-entity monotonic tracking keyed by GUID string
        self.mob_pos_prev: dict[str, tuple[float, float]] = {}
        self.mob_anim_state: dict[str, tuple[int, float]] = {}
        self.mob_last_attack_secs: dict[str, float] = {}
        self.mob_prev_in_attack: dict[str, bool] = {}
        self.prev_icehounds: dict[str, tuple[float, float]] = {}
        self.haz_pos_prev: dict[str, tuple[float, float]] = {}
        self.haz_first_seen: dict[str, float] = {}
        self.loot_first_seen: dict[str, float] = {}

    def observe_rpcs(
        self,
        rpcs: Sequence[dict[str, Any]],
        t: float,
        px: float,
        pz: float,
        torch_skill: bool = True,
    ) -> None:
        for rpc in rpcs or ():
            if not isinstance(rpc, dict):
                continue
            v_id = map_combat_rpc_to_verb(rpc)
            if v_id == V_EAT_GLOWBERRY:
                item = rpc.get("item") or {}
                pref = str(item.get("prefab") or "").lower() if isinstance(item, dict) else ""
                self.pending_glow_eat_until_t = t + 1.5
                self.pending_glow_is_full = pref == "wormlight"
            elif v_id == V_TOSS_TORCH:
                raw_tx = rpc.get("x")
                raw_tz = rpc.get("z")
                tx = float(px if raw_tx is None else raw_tx)
                tz = float(pz if raw_tz is None else raw_tz)
                self.pending_toss = (tx, tz, t + 1.2, bool(torch_skill))
            elif v_id == V_PICKUP_TORCH:
                self.pending_pickup_torch_until_t = t + 2.5
                self.pending_craft_torch_until_t = -99.0
            elif v_id == V_CRAFT_TORCH:
                self.pending_craft_torch_until_t = t + 2.0
                self.pending_pickup_torch_until_t = -99.0

    def extract_frame(self, frame: dict[str, Any]) -> CombatFrameObsResult:
        """Convert one live `combat_rl` JSON snapshot into `(obs_948, move_mask_17, verb_mask_44, slot_guids_16, loot_guids_8)`."""
        t = float(frame.get("sim_t", 0.0) or 0.0)
        dt = max(0.0, t - self.prev_t) if self.prev_t is not None else 0.10
        lc = str(frame.get("lc") or "in_game")
        world = frame.get("world") or {}
        goal = frame.get("goal") or {}
        p = frame.get("p") or frame.get("player") or {}
        inv = p.get("inv") if isinstance(p.get("inv"), dict) else (frame.get("inv") if isinstance(frame.get("inv"), dict) else {})
        craft = frame.get("craft") if isinstance(frame.get("craft"), dict) else (p.get("craft") if isinstance(p.get("craft"), dict) else {})

        px = float(p.get("x", 0.0) or 0.0)
        pz = float(p.get("z", 0.0) or 0.0)
        hp = float(p.get("hp", WILSON_MAX_HP) if p.get("hp") is not None else WILSON_MAX_HP)
        hun = float(p.get("hun", WILSON_MAX_HUNGER) if p.get("hun") is not None else WILSON_MAX_HUNGER)
        san = float(p.get("san", WILSON_MAX_SANITY) if p.get("san") is not None else WILSON_MAX_SANITY)
        alive = (lc == "in_game") and (hp > 0.0)

        # Advance tracked timers
        if self.glow_rem > 0.0:
            self.glow_rem = max(0.0, self.glow_rem - dt)
        if p.get("glow_rem") is not None:
            self.glow_rem = max(self.glow_rem, float(p["glow_rem"]))
        for gt in self.ground_torches:
            gt["rem"] -= dt
        self.ground_torches = [gt for gt in self.ground_torches if gt["rem"] > 0.0]

        if p.get("vx") is not None and p.get("vz") is not None:
            pvx, pvz = float(p["vx"]), float(p["vz"])
        elif self.prev_px is not None and self.prev_pz is not None and dt > 1e-3:
            pvx = (px - self.prev_px) / dt
            pvz = (pz - self.prev_pz) / dt
        else:
            pvx, pvz = 0.0, 0.0

        p_rot_rad = -math.radians(float(p.get("rot", 0.0) or 0.0))
        p_anim = str(p.get("anim") or "").strip().lower()
        p_moving = bool(p.get("moving", p.get("mv", False)))
        raw_busy = bool(p.get("busy", False))
        p_crafting = bool(p.get("crafting", p_anim in ("build_pre", "build_loop")))
        p_busy = raw_busy or p_crafting
        p_attacking = bool(p.get("attacking", p.get("atk", False)))
        p_electrocuted = bool(p.get("electrocuted", False)) or p_anim in (
            "shock", "shock_pst", "shock_to_stun", "electrocute",
        )
        p_frozen = bool(p.get("frozen", False)) or p_anim in ("frozen", "frozen_loop_pst")
        p_flinching = bool(p.get("flinching", False)) or p_anim in ("hit", "hit_darkness") or p_electrocuted or p_frozen

        if p_attacking:
            self.swing_elapsed = (self.swing_elapsed + dt) if self.prev_attacking else 0.0
        else:
            self.swing_elapsed = 0.0
        self.prev_attacking = p_attacking

        on_road = bool(p.get("on_road", False))
        on_web = bool(p.get("on_web", False))
        in_light = bool(p.get("in_light", p.get("lit", True)))
        raw_lval = p.get("light_val", p.get("lval", 1.0 if in_light else 0.0))
        light_val = max(0.0, min(1.0, float(0.0 if raw_lval is None else raw_lval)))

        if in_light:
            self.dark_elapsed = 0.0
        else:
            self.dark_elapsed = min(10.0, self.dark_elapsed + dt)
        if p.get("dark_elapsed") is not None:
            self.dark_elapsed = max(0.0, float(p["dark_elapsed"]))

        shard = str(world.get("shard") or "surface").lower()
        phase = str(world.get("phase") or "day").lower()
        full_moon = bool(world.get("full_moon", False))
        if world.get("needs_light") is not None:
            needs_light = bool(world["needs_light"])
        else:
            needs_light = (shard == "caves") or (phase == "night" and not full_moon)

        taking_fire_dmg = bool(p.get("taking_fire_dmg", p.get("fire_dmg", False)))

        def _get_inv(key: str, default: Any = None) -> Any:
            if key in inv and inv[key] is not None:
                return inv[key]
            if key in craft and craft[key] is not None:
                return craft[key]
            if key in p and p[key] is not None:
                return p[key]
            return default

        hands_raw = p.get("hands")
        hands = str(hands_raw).strip().lower() if hands_raw else None
        hands_pct = float(p.get("hands_pct", 1.0) if p.get("hands_pct") is not None else 1.0)
        head_raw = p.get("head")
        head = str(head_raw).strip().lower() if head_raw else None
        head_pct = float(p.get("head_pct", 0.0) or 0.0)
        body_raw = p.get("body")
        body = str(body_raw).strip().lower() if body_raw else None
        body_pct = float(p.get("body_pct", 0.0) or 0.0)

        slurper_on_head = bool(
            p.get("head_slurper", p.get("slurper_head", False))
            or head == "slurper"
            or (head is not None and head.startswith("bat_boss"))
        )
        wearing_backpack = bool(
            p.get("wearing_backpack", False) or (body in BACKPACK_PREFABS)
        )
        head_insulated = bool(
            (not slurper_on_head)
            and (
                bool(p.get("head_insulated", False))
                or (head in INSULATED_HEAD_PREFABS)
            )
        )
        body_insulated = bool(
            (not wearing_backpack)
            and (
                bool(p.get("body_insulated", False))
                or (body in INSULATED_BODY_PREFABS)
            )
        )
        wearing_yellowamulet = bool(
            (not wearing_backpack)
            and (not body_insulated)
            and (
                bool(p.get("wearing_yellowamulet", False))
                or (body == "yellowamulet")
            )
        )
        if p.get("is_insulated") is not None:
            is_insulated = bool(p["is_insulated"])
        else:
            is_insulated = bool(head_insulated or body_insulated)
        if slurper_on_head or head_insulated:
            head_pct = 0.0
        if wearing_backpack or wearing_yellowamulet or body_insulated:
            body_pct = 0.0

        # Abstract equipped weapon attributes (honor precomputed 0.21.0 floats or compute from Build 768999 table)
        w_dmg, w_upct, w_hits, w_spd, w_ign, w_sand, w_role, w_rng = weapon_attributes(hands, hands_pct)
        if _get_inv("hands_role") is not None:
            w_role = max(0, min(3, int(_get_inv("hands_role"))))
        eq_dmg = float(_get_inv("eq_dmg")) if _get_inv("eq_dmg") is not None else w_dmg
        eq_uses_pct = float(_get_inv("eq_uses_pct")) if (_get_inv("eq_uses_pct") is not None and hands is not None) else w_upct
        eq_hits_rem = int(_get_inv("eq_hits_rem")) if (_get_inv("eq_hits_rem") is not None and hands is not None) else w_hits
        eq_range = float(_get_inv("eq_range")) if _get_inv("eq_range") is not None else w_rng
        eq_ignites = bool(_get_inv("eq_ignites")) if _get_inv("eq_ignites") is not None else w_ign
        eq_san_drain = float(_get_inv("eq_san_drain")) if _get_inv("eq_san_drain") is not None else w_sand

        # Abstract head/body armor attributes
        head_abs = float(_get_inv("head_absorb")) if _get_inv("head_absorb") is not None else (
            0.0 if (slurper_on_head or head_pct <= 0.0) else head_armor_absorb(head)
        )
        b_abs_def, _, b_spd_def = body_armor_stats(body)
        body_abs = float(_get_inv("body_absorb")) if _get_inv("body_absorb") is not None else (
            0.0 if (wearing_backpack or wearing_yellowamulet or body_insulated or body_pct <= 0.0) else b_abs_def
        )
        head_dur_pct = 0.0 if head_abs <= 0.0 else max(0.0, min(1.0, head_pct))
        body_dur_pct = 0.0 if body_abs <= 0.0 else max(0.0, min(1.0, body_pct))

        # Stowed weapons, speed tool, spare armors from raw_items OR legacy/0.21.1 summary fields
        raw_items = inv.get("items", p.get("inv_items"))
        stowed_melee: list[tuple[float, int]] = []
        spare_heads: list[tuple[float, float]] = []
        spare_bodies: list[tuple[float, float]] = []
        inv_best_speed_mult = 1.0

        if isinstance(raw_items, list):
            for it in raw_items:
                if not isinstance(it, dict):
                    continue
                ip = str(it.get("prefab") or "").strip().lower()
                if not ip:
                    continue
                cnt = max(1, int(it.get("count", it.get("stacksize", 1)) or 1))
                ipct = float(
                    it.get("pct", it.get("fresh", it.get("perish", it.get("perish_percent", 1.0))))
                    if any(it.get(k) is not None for k in ("pct", "fresh", "perish", "perish_percent"))
                    else 1.0
                )
                if ip in WEAPON_STATS:
                    idmg, _, ihits, ispd, _, _, irole, _ = weapon_attributes(ip, ipct)
                    if irole == HANDS_ROLE_MELEE and ihits > 0:
                        for _ in range(cnt):
                            stowed_melee.append((idmg, ihits))
                    if ispd > 1.01 and ihits > 0:
                        inv_best_speed_mult = max(inv_best_speed_mult, ispd)
                if ip in HEAD_ARMOR_STATS and ipct > 0.0:
                    for _ in range(cnt):
                        spare_heads.append((HEAD_ARMOR_STATS[ip][0], max(0.0, min(1.0, ipct))))
                if ip in BODY_ARMOR_STATS and ipct > 0.0:
                    for _ in range(cnt):
                        spare_bodies.append((BODY_ARMOR_STATS[ip][0], max(0.0, min(1.0, ipct))))

        # Also support legacy/summary inventory keys (hambat_pct/has_spear/has_axe/has_pickaxe/spare_hats/spare_armorwood)
        hambat_fresh = float(_get_inv("hambat_pct", _get_inv("hambat_fresh", 0.0)) or 0.0)
        if not stowed_melee:
            if (hambat_fresh > 0.0 or bool(_get_inv("has_hambat", False))) and hands != "hambat":
                stowed_melee.append((weapon_damage("hambat", hambat_fresh or 1.0), 999))
            if bool(_get_inv("has_spear", False)) and hands != "spear":
                stowed_melee.append((34.0, 150))
            if bool(_get_inv("has_axe", _get_inv("has_axe_any", False))) and hands not in AXE_PREFABS:
                stowed_melee.append((27.2, 100))
            if bool(_get_inv("has_pickaxe", _get_inv("has_pickaxe_any", False))) and hands not in PICKAXE_PREFABS:
                stowed_melee.append((27.2, 33))
            if bool(_get_inv("has_hammer", False)) and hands != "hammer":
                stowed_melee.append((17.0, 75))

        if _get_inv("best_inv_dmg") is not None:
            best_inv_dmg = float(_get_inv("best_inv_dmg"))
        else:
            best_inv_dmg = max((d for d, _ in stowed_melee), default=0.0)

        if _get_inv("best_inv_hits") is not None:
            best_inv_hits = int(_get_inv("best_inv_hits"))
        else:
            best_inv_hits = max(
                (h for d, h in stowed_melee if d >= best_inv_dmg - 0.1),
                default=0,
            )

        if _get_inv("backup_melee_cnt") is not None:
            backup_melee_cnt = int(_get_inv("backup_melee_cnt"))
        else:
            backup_melee_cnt = len(stowed_melee)

        if (bool(_get_inv("has_cane", False)) or bool(_get_inv("has_orangestaff", False))) and hands not in ("cane", "orangestaff"):
            inv_best_speed_mult = max(inv_best_speed_mult, 1.25)
        if _get_inv("speed_item_bonus") is not None:
            raw_spd_bon = max(0.0, float(_get_inv("speed_item_bonus")))
            if raw_spd_bon > 0.0:
                inv_best_speed_mult = max(inv_best_speed_mult, 1.0 + raw_spd_bon)
        elif bool(_get_inv("has_speed_item", False)) and inv_best_speed_mult <= 1.01 and w_spd <= 1.01:
            inv_best_speed_mult = 1.25

        has_speed_item = (
            bool(_get_inv("has_speed_item"))
            if _get_inv("has_speed_item") is not None
            else (inv_best_speed_mult > 1.01 or w_spd > 1.01)
        )
        if _get_inv("speed_item_bonus") is not None:
            speed_item_bonus = max(0.0, float(_get_inv("speed_item_bonus")))
        else:
            speed_item_bonus = max(0.0, max(inv_best_speed_mult, w_spd) - 1.0)

        best_head_pair = (
            max(spare_heads, key=lambda x: x[0] * 100.0 + x[1]) if spare_heads else None
        )
        best_body_pair = (
            max(spare_bodies, key=lambda x: x[0] * 100.0 + x[1]) if spare_bodies else None
        )
        spare_head_cnt = (
            int(_get_inv("spare_head_cnt"))
            if _get_inv("spare_head_cnt") is not None
            else (len(spare_heads) if spare_heads else int(_get_inv("spare_hats", _get_inv("hats", 0)) or 0))
        )
        best_spare_head_abs = (
            float(_get_inv("best_spare_head_abs"))
            if _get_inv("best_spare_head_abs") is not None
            else (best_head_pair[0] if best_head_pair is not None else (0.80 if spare_head_cnt > 0 else 0.0))
        )
        best_spare_head_pct = (
            float(_get_inv("best_spare_head_pct"))
            if _get_inv("best_spare_head_pct") is not None
            else (best_head_pair[1] if best_head_pair is not None else (1.0 if spare_head_cnt > 0 else 0.0))
        )
        spare_body_cnt = (
            int(_get_inv("spare_body_cnt"))
            if _get_inv("spare_body_cnt") is not None
            else (len(spare_bodies) if spare_bodies else int(_get_inv("spare_armorwood", 0) or 0))
        )
        best_spare_body_abs = (
            float(_get_inv("best_spare_body_abs"))
            if _get_inv("best_spare_body_abs") is not None
            else (best_body_pair[0] if best_body_pair is not None else (0.80 if spare_body_cnt > 0 else 0.0))
        )
        best_spare_body_pct = (
            float(_get_inv("best_spare_body_pct"))
            if _get_inv("best_spare_body_pct") is not None
            else (best_body_pair[1] if best_body_pair is not None else (1.0 if spare_body_cnt > 0 else 0.0))
        )

        # Effective move_speed_mult (speed / 6.0): live DST locomotor.lua:624-651 web overrides road!
        if p.get("move_speed_mult") is not None:
            move_speed_mult = float(p["move_speed_mult"])
        elif p.get("run_speed") is not None:
            move_speed_mult = float(p["run_speed"]) / WILSON_BASE_RUN_SPEED
        else:
            body_spd = (
                YELLOWAMULET_SPEED_MULT
                if wearing_yellowamulet
                else (1.0 if (wearing_backpack or body_insulated) else b_spd_def)
            )
            mult = w_spd * body_spd
            if on_web:
                mult *= 0.60
            elif on_road:
                mult *= 1.30
            move_speed_mult = mult

        # Survival & light counts
        has_lantern_carried = bool(_get_inv("has_lantern", _get_inv("has_lantern_carried", False))) or hands == "lantern"
        lantern_pct = float(_get_inv("lantern_pct", 0.0) or 0.0)
        if hands == "lantern" and lantern_pct <= 0.0:
            lantern_pct = max(0.0, min(1.0, hands_pct))
        torch_cnt = int(_get_inv("torch_cnt", 0) or 0)
        torch_skill = bool(_get_inv("torch_skill", _get_inv("has_torch_toss", False)))
        panflute_uses = int(_get_inv("panflute_uses", 0) or 0)
        glow_cnt = int(_get_inv("glow_cnt", 0) or 0)
        bulb_cnt = int(_get_inv("bulb_cnt", 0) or 0)

        if raw_items is not None:
            quick_heal_cnt, slow_heal_cnt = count_heal_items(raw_items)
        else:
            quick_heal_cnt = int(_get_inv("quick_heal_cnt", 0) or 0)
            slow_heal_cnt = int(_get_inv("slow_heal_cnt", 0) or 0)

        can_craft_torch = bool(_get_inv("can_craft_torch", False))
        can_craft_head_armor = bool(
            _get_inv("can_craft_head_armor", _get_inv("can_craft_hat", _get_inv("can_craft_footballhat", False)))
        )
        can_craft_body_armor = bool(
            _get_inv("can_craft_body_armor", _get_inv("can_craft_armorwood", _get_inv("can_craft_armorgrass", False)))
        )
        can_craft_weapon = bool(
            _get_inv("can_craft_weapon", _get_inv("can_craft_spear", _get_inv("can_craft_axe", _get_inv("can_craft_pickaxe", False))))
        )
        if _get_inv("best_craft_weapon_dmg") is not None:
            best_craft_weapon_dmg = float(_get_inv("best_craft_weapon_dmg"))
        elif can_craft_weapon:
            if bool(_get_inv("can_craft_hambat", False)):
                best_craft_weapon_dmg = 59.5
            elif bool(_get_inv("can_craft_spear", False)):
                best_craft_weapon_dmg = 34.0
            else:
                best_craft_weapon_dmg = 27.2
        else:
            best_craft_weapon_dmg = 0.0
        inv_free_slots = int(_get_inv("free_slots", _get_inv("inv_free_slots", 5)) or 0)

        # Confirm glowberry eat / torch toss / pickup from inventory deltas
        if self.prev_glow_cnt is not None and glow_cnt < self.prev_glow_cnt and t <= self.pending_glow_eat_until_t:
            self.glow_rem = 240.0 if self.pending_glow_is_full else GLOWBERRY_DURATION_SECS
            self.pending_glow_eat_until_t = -99.0
        elif t > self.pending_glow_eat_until_t:
            self.pending_glow_eat_until_t = -99.0

        if self.prev_torch_cnt is not None and torch_cnt < self.prev_torch_cnt:
            if self.pending_toss is not None and t <= self.pending_toss[2]:
                if _is_valid_torch_toss_confirm(raw_busy, p_anim):
                    tx_p, tz_p, _, t_skill = self.pending_toss
                    self.ground_torches.append(
                        {
                            "x": tx_p,
                            "z": tz_p,
                            "rem": TORCH_SKILL_DURATION_SECS if t_skill else TORCH_BASE_DURATION_SECS,
                            "r": TORCH_SKILL_LIGHT_RADIUS if t_skill else TORCH_BASE_LIGHT_RADIUS,
                            "land_t": t + 0.35,
                        }
                    )
                self.pending_toss = None
        elif self.pending_toss is not None and t > self.pending_toss[2]:
            self.pending_toss = None

        if self.prev_torch_cnt is not None and torch_cnt > self.prev_torch_cnt:
            if t <= self.pending_craft_torch_until_t:
                self.pending_craft_torch_until_t = -99.0
            elif t <= self.pending_pickup_torch_until_t and self.ground_torches:
                best_i = min(
                    range(len(self.ground_torches)),
                    key=lambda gi: math.hypot(self.ground_torches[gi]["x"] - px, self.ground_torches[gi]["z"] - pz),
                )
                if math.hypot(self.ground_torches[best_i]["x"] - px, self.ground_torches[best_i]["z"] - pz) <= 4.5:
                    self.ground_torches.pop(best_i)
                self.pending_pickup_torch_until_t = -99.0
        if t > self.pending_pickup_torch_until_t:
            self.pending_pickup_torch_until_t = -99.0
        if t > self.pending_craft_torch_until_t:
            self.pending_craft_torch_until_t = -99.0

        raw_wet = float(p.get("wetness", p.get("wetness_pct", 0.0)) or 0.0)
        wetness_pct = max(0.0, min(1.0, raw_wet / 100.0 if raw_wet > 1.0 else raw_wet))
        if p.get("carrying_meat") is not None:
            carrying_meat = bool(p["carrying_meat"])
        elif raw_items is not None:
            carrying_meat = detect_carrying_meat(raw_items)
        else:
            carrying_meat = slow_heal_cnt > 0

        # Goal conditioning (Block 2: offsets 68..84)
        raw_mode = goal.get("mode", GOAL_ENGAGE_TARGET)
        if isinstance(raw_mode, int):
            mode_id = max(0, min(3, raw_mode))
        else:
            mode_id = GOAL_MODE_TO_ID.get(str(raw_mode), GOAL_ENGAGE_TARGET)

        raw_targets = goal.get("target_ids") or []
        target_id_set = {str(tid) for tid in raw_targets if tid is not None}

        flee_dx, flee_dz, has_flee = 0.0, 0.0, False
        if goal.get("has_flee_bearing") is not False:
            if goal.get("flee_dx") is not None and goal.get("flee_dz") is not None:
                fx, fz = float(goal["flee_dx"]), float(goal["flee_dz"])
                fn = math.hypot(fx, fz)
                if fn > 1e-4:
                    flee_dx, flee_dz, has_flee = fx / fn, fz / fn, True
            elif goal.get("flee_bearing") is not None:
                fb = goal["flee_bearing"]
                if isinstance(fb, dict) and fb.get("x") is not None and fb.get("z") is not None:
                    fx, fz = float(fb["x"]), float(fb["z"])
                    fn = math.hypot(fx, fz)
                    if fn > 1e-4:
                        flee_dx, flee_dz, has_flee = fx / fn, fz / fn, True
                elif isinstance(fb, (int, float)) and not isinstance(fb, bool):
                    flee_dx, flee_dz, has_flee = math.cos(float(fb)), math.sin(float(fb)), True

        heal_allowed = bool(goal.get("heal_allowed", goal.get("allow_heal", True)))
        allow_panflute = bool(goal.get("allow_panflute", True))
        allow_craft = bool(goal.get("allow_incombat_craft", goal.get("allow_craft", True)))
        preserve_backpack = bool(goal.get("preserve_backpack", True))
        raw_budget = goal.get("time_budget_rem")
        time_budget_rem = 1.0 if raw_budget is None else max(0.0, min(1.0, float(raw_budget) / 60.0))

        loot_mode_str = str(goal.get("loot_mode") or "").strip().lower()
        if goal.get("loot_mode_urgent") is not None:
            loot_mode_urgent = bool(goal["loot_mode_urgent"])
        else:
            loot_mode_urgent = loot_mode_str in ("urgent_only", "wanted", "all_drops") or bool(goal.get("want_loot_urgent"))
        if goal.get("loot_mode_wanted") is not None:
            loot_mode_wanted = bool(goal["loot_mode_wanted"])
        else:
            loot_mode_wanted = loot_mode_str in ("wanted", "all_drops") or bool(goal.get("want_loot_optional"))

        raw_urgent_prefs = goal.get("want_loot_urgent")
        urgent_loot_set = (
            {str(x).strip().lower() for x in raw_urgent_prefs if x}
            if isinstance(raw_urgent_prefs, (list, tuple, set))
            else set(DEFAULT_URGENT_LOOT_PREFABS)
        )
        raw_opt_prefs = goal.get("want_loot_optional")
        optional_loot_set = (
            {str(x).strip().lower() for x in raw_opt_prefs if x}
            if isinstance(raw_opt_prefs, (list, tuple, set))
            else set()
        )

        # -------------------------------------------------------------------
        # Process visible mobs (Block 3: offsets 84..596)
        # -------------------------------------------------------------------
        raw_mobs = frame.get("mobs") or []
        cur_icehounds: dict[str, tuple[float, float]] = {}
        seen_mob_guids: set[str] = set()
        mob_records: list[dict[str, Any]] = []
        derived_hazards: list[dict[str, Any]] = []

        for idx_m, m in enumerate(raw_mobs):
            if not isinstance(m, dict):
                continue
            pref = str(m.get("prefab") or "").strip().lower()
            if pref == "minotaur":
                continue
            guid = str(m.get("id") if m.get("id") is not None else f"mob_{idx_m}")
            mx = float(m.get("x", 0.0) or 0.0)
            mz = float(m.get("z", 0.0) or 0.0)
            dist = math.hypot(mx - px, mz - pz)
            sp_id = detect_species_id(pref, m, player_san=san)

            if bool(m.get("dead", False)) or ("isdead" in _tag_set(m)):
                if sp_id == 12 and dist <= 4.0:
                    self.cold_chill_until_t = max(self.cold_chill_until_t, t + 3.0)
                continue

            if sp_id == 12:
                cur_icehounds[guid] = (mx, mz)
            if dist > ENTITY_OBS_RANGE:
                continue

            seen_mob_guids.add(guid)
            if m.get("vx") is not None and m.get("vz") is not None:
                mvx, mvz = float(m["vx"]), float(m["vz"])
            elif guid in self.mob_pos_prev and dt > 1e-3:
                ox, oz = self.mob_pos_prev[guid]
                mvx, mvz = (mx - ox) / dt, (mz - oz) / dt
            else:
                mvx, mvz = 0.0, 0.0
            self.mob_pos_prev[guid] = (mx, mz)

            m_rot_rad = -math.radians(float(m.get("rot", 0.0) or 0.0))
            fcos, fsin = math.cos(m_rot_rad), math.sin(m_rot_rad)
            fdot = max(-1.0, min(1.0, ((px - mx) * fcos + (pz - mz) * fsin) / dist)) if dist > 1e-4 else 1.0

            raw_pr = m.get("phys_r")
            phys_r = float(0.5 if raw_pr is None else raw_pr)
            tags = _tag_set(m)
            is_goal_tgt = guid in target_id_set
            targeting = bool(m.get("targeting", m.get("targeting_player", False)))
            hostile = (
                bool(m.get("hostile", False))
                or ("hostile" in tags)
                or (
                    sp_id == SPECIES_NAME_TO_ID["lightninggoat_charged"]
                    and m.get("hostile") is not False
                )
            )
            is_attack_tag = bool(m.get("atk", m.get("is_attack_tag", False))) or ("attack" in tags)
            is_burning = bool(m.get("burning", m.get("is_burning", False))) or ("fire" in tags)
            is_sleeping = bool(m.get("sleeping", m.get("is_sleeping", False))) or ("sleeping" in tags)
            noattack = bool(m.get("noattack", False)) or ("noattack" in tags)
            invisible = bool(m.get("invisible", False)) or ("invisible" in tags)
            can_see = bool(m.get("can_see", True))
            can_attack = bool(
                m.get("can_attack", m.get("can_hit", True))
                and can_see
                and not noattack
                and not invisible
            )

            anim_raw = str(m.get("anim") or "")
            u_anim = map_unified_anim(anim_raw, sp_id, m)
            prev_pair = self.mob_anim_state.get(guid)
            if prev_pair is not None and prev_pair[0] == u_anim:
                start_t = prev_pair[1]
            else:
                start_t = t
                self.mob_anim_state[guid] = (u_anim, start_t)
            state_elapsed = max(0.0, t - start_t)
            if m.get("state_elapsed") is not None:
                state_elapsed = max(0.0, float(m["state_elapsed"]))

            # `rev 13`: Strictly client-observable elapsed seconds since rising edge of mob attack
            # (`mobs.rs:634-643`: init 12.0, rising edge -> 0.0, monotonic +dt clamped 12.0).
            in_obs_attack = bool(is_attack_tag or u_anim in (ANIM_WINDUP, ANIM_ATTACK_ACTIVE))
            if m.get("obs_secs_since_last_attack") is not None:
                secs_since_last_atk = max(0.0, min(12.0, float(m["obs_secs_since_last_attack"])))
            elif m.get("secs_since_last_attack") is not None:
                secs_since_last_atk = max(0.0, min(12.0, float(m["secs_since_last_attack"])))
            else:
                if guid not in self.mob_last_attack_secs:
                    secs_since_last_atk = 0.0 if in_obs_attack else 12.0
                else:
                    prev_in_atk = self.mob_prev_in_attack.get(guid, False)
                    if in_obs_attack and not prev_in_atk:
                        secs_since_last_atk = 0.0
                    else:
                        secs_since_last_atk = min(12.0, self.mob_last_attack_secs[guid] + dt)
            self.mob_last_attack_secs[guid] = secs_since_last_atk
            self.mob_prev_in_attack[guid] = in_obs_attack

            is_scary = bool(m.get("scarytoprey")) or ("scarytoprey" in tags)
            is_shell = bool(m.get("shell")) or ("shell" in tags)
            is_variant = bool(
                m.get("variant")
                or m.get("is_variant_special")
                or (sp_id in (SPECIES_NAME_TO_ID["slurtle"], SPECIES_NAME_TO_ID["snurtle"]) and is_shell)
                or (sp_id == SPECIES_NAME_TO_ID["bee"] and is_scary)
                or (sp_id == SPECIES_NAME_TO_ID["beefalo"] and (is_scary or hostile))
                or sp_id in (
                    SPECIES_NAME_TO_ID["frankenpig"],
                    SPECIES_NAME_TO_ID["bunnyman_beardlord"],
                    SPECIES_NAME_TO_ID["knight_nightmare"],
                    SPECIES_NAME_TO_ID["bishop_nightmare"],
                    SPECIES_NAME_TO_ID["rook_nightmare"],
                    SPECIES_NAME_TO_ID["lightninggoat_charged"],
                )
                or pref == "mermguard"
            )
            in_melee = dist <= (eq_range + phys_r + 0.1)

            mob_records.append(
                {
                    "guid": guid,
                    "species_id": sp_id,
                    "ent": m,
                    "x": mx,
                    "z": mz,
                    "dist": dist,
                    "vx": mvx,
                    "vz": mvz,
                    "fcos": fcos,
                    "fsin": fsin,
                    "fdot": fdot,
                    "phys_r": phys_r,
                    "is_goal_target": is_goal_tgt,
                    "targeting_player": targeting,
                    "hostile": hostile,
                    "can_attack": can_attack,
                    "can_see": can_see,
                    "u_anim": u_anim,
                    "state_elapsed": state_elapsed,
                    "is_attack_tag": is_attack_tag,
                    "is_burning": is_burning,
                    "is_sleeping": is_sleeping,
                    "is_variant_special": is_variant,
                    "in_melee_range": in_melee,
                    "secs_since_last_attack": secs_since_last_atk,
                }
            )

        for old_gid, (ix, iz) in self.prev_icehounds.items():
            if old_gid not in cur_icehounds and math.hypot(ix - px, iz - pz) <= 4.0:
                self.cold_chill_until_t = max(self.cold_chill_until_t, t + 3.0)
        self.prev_icehounds = cur_icehounds

        for k in list(self.mob_pos_prev.keys()):
            if k not in seen_mob_guids:
                self.mob_pos_prev.pop(k, None)
                self.mob_anim_state.pop(k, None)
                self.mob_last_attack_secs.pop(k, None)
                self.mob_prev_in_attack.pop(k, None)

        mob_records.sort(
            key=lambda r: (
                0 if r["is_goal_target"] else 1,
                0 if (r["targeting_player"] or r["is_attack_tag"]) else 1,
                0 if r["hostile"] else 1,
                round(r["dist"], 6),
                _guid_sort_key(r["guid"]),
            )
        )
        top_mobs = mob_records[:MAX_MOBS]

        for m in top_mobs:
            sp_id = m["species_id"]
            if sp_id in (30, 31) and m["u_anim"] in (ANIM_WINDUP, ANIM_ATTACK_ACTIVE):
                derived_hazards.append(
                    {
                        "id": f"rook_lane_{m['guid']}",
                        "kind_id": HAZ_ROOK_CHARGE_LANE,
                        "x": m["x"] + 6.0 * m["fcos"],
                        "z": m["z"] + 6.0 * m["fsin"],
                        "vx": 16.0 * m["fcos"],
                        "vz": 16.0 * m["fsin"],
                        "r": 2.5,
                        "is_damaging": True,
                        "is_light_source": False,
                        "is_active_or_landed": m["u_anim"] == ANIM_ATTACK_ACTIVE,
                        "can_see": m["can_see"],
                        "is_destructible": False,
                    }
                )
            if sp_id in (21, 22) and m["is_burning"]:
                derived_hazards.append(
                    {
                        "id": f"burn_shell_{m['guid']}",
                        "kind_id": HAZ_HOUNDFIRE_OR_FIRE,
                        "x": m["x"],
                        "z": m["z"],
                        "vx": m["vx"],
                        "vz": m["vz"],
                        "r": 3.0,
                        "is_damaging": True,
                        "is_light_source": True,
                        "is_active_or_landed": True,
                        "can_see": m["can_see"],
                        "is_destructible": False,
                    }
                )

        coldness = float(p.get("coldness", 0.0) or 0.0)
        in_cold_chill = (
            bool(p.get("in_cold_chill", False))
            or p_frozen
            or (coldness > 0.0)
            or (t <= self.cold_chill_until_t)
        )

        # -------------------------------------------------------------------
        # Process hazards, lights, webs & obstacles (Block 4: offsets 596..788)
        # Note: Dropped gear & loot route cleanly into Block 5 `loot_tokens[8]`!
        # -------------------------------------------------------------------
        raw_hazards = list(frame.get("hazards") or [])
        for extra_key in ("lights", "obstacles"):
            extra_list = frame.get(extra_key)
            if isinstance(extra_list, list):
                raw_hazards.extend(extra_list)
        raw_hazards.extend(derived_hazards)

        # Also route any dropped gear passed in legacy `drops` or `hazards` into loot_candidates
        loot_candidates_raw: list[dict[str, Any]] = []
        for lk in ("loot", "dropped_gear", "drops"):
            lst = frame.get(lk)
            if isinstance(lst, list):
                for item in lst:
                    if isinstance(item, dict):
                        loot_candidates_raw.append(item)

        recorded_torches: list[dict[str, Any]] = []
        haz_records: list[dict[str, Any]] = []
        fire_positions: list[tuple[float, float]] = []
        seen_haz_guids: set[str] = set()
        solid_obstacles_for_rays: list[tuple[float, float, float]] = []
        web_zones_for_rays: list[tuple[float, float, float]] = []
        lights_for_rays: list[tuple[float, float, float]] = []

        has_ground_lantern_any = False
        near_vis_lantern = False
        near_lit_gl_needs_fuel = False
        near_vis_torch = False

        for idx_h, h in enumerate(raw_hazards):
            if not isinstance(h, dict):
                continue
            hx = float(h.get("x", 0.0) or 0.0)
            hz = float(h.get("z", 0.0) or 0.0)
            dist = math.hypot(hx - px, hz - pz)
            kid, rad, is_dmg, is_lgt, is_dest = classify_hazard(h)

            if kid == HAZ_DROPPED_GEAR:
                # Route dropped gear to dedicated `loot_tokens[8]` so hazards never evict dropped gear!
                # Strip hazard `kind_id=13` so loot classification resolves to `LOOT_DROPPED_GEAR=0`.
                loot_item = {k: v for k, v in h.items() if k != "kind_id"}
                loot_item["dropped_gear"] = True
                loot_candidates_raw.append(loot_item)
                continue

            if kid == HAZ_CAMPFIRE_OR_AMBIENT_LIGHT and dist > AMBIENT_LIGHT_OBS_RANGE:
                if is_lgt and rad > 0.0:
                    lights_for_rays.append((hx, hz, rad))
                continue
            if kid in (HAZ_DESTRUCTIBLE_OBSTACLE, HAZ_PERMANENT_BARRIER, HAZ_WATER_OR_POND):
                if dist <= RAY_MAX_RANGE + rad:
                    solid_obstacles_for_rays.append((hx, hz, rad))
                if dist > OBSTACLE_OBS_RANGE:
                    continue
            if dist > ENTITY_OBS_RANGE:
                continue

            h_guid = str(h.get("id") if h.get("id") is not None else f"haz_{kid}_{idx_h}")
            seen_haz_guids.add(h_guid)

            if h.get("vx") is not None and h.get("vz") is not None:
                hvx, hvz = float(h["vx"]), float(h["vz"])
            elif h_guid in self.haz_pos_prev and dt > 1e-3:
                ox, oz = self.haz_pos_prev[h_guid]
                hvx, hvz = (hx - ox) / dt, (hz - oz) / dt
            else:
                hvx, hvz = 0.0, 0.0
            self.haz_pos_prev[h_guid] = (hx, hz)

            first_t = self.haz_first_seen.setdefault(h_guid, t)
            age_secs = max(0.0, t - first_t)
            if h.get("age_secs") is not None:
                age_secs = max(0.0, float(h["age_secs"]))

            can_see_h = bool(h.get("can_see", h.get("vis", True)))
            default_active = kid not in (HAZ_BISHOP_TARGET_FX, HAZ_FALLING_DEBRIS)
            if "is_active_or_landed" in h and h["is_active_or_landed"] is not None:
                is_active = bool(h["is_active_or_landed"])
            elif "active" in h and h["active"] is not None:
                is_active = bool(h["active"])
            elif "landed" in h and h["landed"] is not None:
                is_active = bool(h["landed"])
            elif "lit" in h and h["lit"] is not None:
                is_active = bool(h["lit"])
            else:
                is_active = default_active

            if kid == HAZ_HOUNDFIRE_OR_FIRE:
                fire_positions.append((hx, hz))
            elif kid == HAZ_DROPPED_LANTERN:
                has_ground_lantern_any = True
                is_lgt = is_active and rad > 0.2
                if can_see_h and dist <= INTERACT_RANGE:
                    near_vis_lantern = True
                    gl_pct = (
                        float(h["pct"])
                        if h.get("pct") is not None
                        else max(0.0, min(1.0, (rad - LANTERN_MIN_RADIUS) / (LANTERN_MAX_RADIUS - LANTERN_MIN_RADIUS)))
                    )
                    if is_lgt and 0.015 <= gl_pct < 0.995:
                        near_lit_gl_needs_fuel = True
            elif kid == HAZ_GROUND_TORCH:
                recorded_torches.append({"id": h_guid, "x": hx, "z": hz, "r": rad, "landed": is_active})
                if is_active and can_see_h and dist <= INTERACT_RANGE:
                    near_vis_torch = True
            elif kid == HAZ_SPIDERWEB_ZONE:
                web_zones_for_rays.append((hx, hz, rad))

            if is_lgt and rad > 0.0:
                lights_for_rays.append((hx, hz, rad))

            is_interactable = bool(
                can_see_h
                and dist <= INTERACT_RANGE
                and (kid == HAZ_DROPPED_LANTERN or (kid == HAZ_GROUND_TORCH and is_active))
            )
            haz_records.append(
                {
                    "guid": h_guid,
                    "tier": HAZARD_PRIORITY_TIER[kid],
                    "kind_id": kid,
                    "x": hx,
                    "z": hz,
                    "dist": dist,
                    "vx": hvx,
                    "vz": hvz,
                    "r": rad,
                    "is_damaging": is_dmg,
                    "is_light_source": is_lgt,
                    "is_interactable": is_interactable,
                    "is_active_or_landed": is_active,
                    "age_secs": age_secs,
                    "can_see": can_see_h,
                    "is_destructible": is_dest,
                }
            )

        for gi, gt in enumerate(self.ground_torches):
            if any(math.hypot(rt["x"] - gt["x"], rt["z"] - gt["z"]) <= 2.5 for rt in recorded_torches):
                continue
            d_gt = math.hypot(gt["x"] - px, gt["z"] - pz)
            landed = t >= gt["land_t"]
            if landed and d_gt <= INTERACT_RANGE:
                near_vis_torch = True
            lights_for_rays.append((gt["x"], gt["z"], gt["r"]))
            haz_records.append(
                {
                    "guid": f"tracked_torch_{gi}",
                    "tier": HAZARD_PRIORITY_TIER[HAZ_GROUND_TORCH],
                    "kind_id": HAZ_GROUND_TORCH,
                    "x": gt["x"],
                    "z": gt["z"],
                    "dist": d_gt,
                    "vx": 0.0,
                    "vz": 0.0,
                    "r": gt["r"],
                    "is_damaging": False,
                    "is_light_source": True,
                    "is_interactable": landed and d_gt <= INTERACT_RANGE,
                    "is_active_or_landed": landed,
                    "age_secs": max(0.0, t - (gt["land_t"] - 0.35)),
                    "can_see": True,
                    "is_destructible": False,
                }
            )

        for k in list(self.haz_pos_prev.keys()):
            if k not in seen_haz_guids:
                self.haz_pos_prev.pop(k, None)
                self.haz_first_seen.pop(k, None)

        haz_records.sort(
            key=lambda r: (r["tier"], round(r["dist"], 6), _guid_sort_key(r["guid"]))
        )
        top_hazards = haz_records[:MAX_HAZARDS]

        # -------------------------------------------------------------------
        # Process dedicated loot & dropped-gear tokens (Block 5: offsets 788..884)
        # -------------------------------------------------------------------
        loot_records: list[dict[str, Any]] = []
        seen_loot_guids: set[str] = set()
        for idx_l, lt in enumerate(loot_candidates_raw):
            if not isinstance(lt, dict):
                continue
            pref = str(lt.get("prefab") or "").strip().lower()
            tags = _tag_set(lt)
            # Strictly exclude live animals/birds (fixes R1 robin-in-dropped_gear bug!)
            if pref in LIVE_ANIMAL_EXCLUDE_PREFABS or "animal" in tags or "bird" in tags:
                continue
            if pref in ("lantern", "torch") and not bool(lt.get("dropped_gear")):
                # Lantern/ground torch have dedicated light verbs (`PICKUP_LANTERN`/`PICKUP_TORCH`)
                continue

            l_guid = str(
                lt.get("id")
                if lt.get("id") is not None
                else (lt.get("guid") if lt.get("guid") is not None else f"loot_{pref}_{idx_l}")
            )
            if l_guid in seen_loot_guids:
                continue
            lx = float(lt.get("x", 0.0) or 0.0)
            lz = float(lt.get("z", 0.0) or 0.0)
            dist = math.hypot(lx - px, lz - pz)
            if dist > ENTITY_OBS_RANGE:
                continue

            is_dropped_gear = bool(
                lt.get("dropped_gear")
                or lt.get("is_dropped_gear")
                or lt.get("stolen")
                or pref in DROPPED_GEAR_PREFABS
            )
            has_explicit_urgent = (
                ("urgent" in lt and lt["urgent"] is not None)
                or ("is_urgent" in lt and lt["is_urgent"] is not None)
            )
            if has_explicit_urgent:
                raw_u = lt["urgent"] if ("urgent" in lt and lt["urgent"] is not None) else lt["is_urgent"]
                is_urgent = bool(raw_u)
            else:
                is_urgent = pref in urgent_loot_set and (
                    loot_mode_urgent or lt.get("kind_id") == LOOT_URGENT_MEAT_PIGSKIN
                )

            has_explicit_wanted = (
                ("wanted" in lt and lt["wanted"] is not None)
                or ("is_wanted" in lt and lt["is_wanted"] is not None)
            )
            if has_explicit_wanted:
                raw_w = lt["wanted"] if ("wanted" in lt and lt["wanted"] is not None) else lt["is_wanted"]
                is_wanted = bool(raw_w)
            else:
                is_wanted = (
                    is_urgent
                    or is_dropped_gear
                    or (pref in optional_loot_set and loot_mode_wanted)
                    or (loot_mode_str == "all_drops")
                )

            if lt.get("kind_id") is not None or lt.get("loot_kind_id") is not None:
                raw_lk = lt.get("loot_kind_id") if lt.get("loot_kind_id") is not None else lt.get("kind_id")
                lkind = max(0, min(3, int(raw_lk)))
            elif is_dropped_gear:
                lkind = LOOT_DROPPED_GEAR
            elif is_urgent:
                lkind = LOOT_URGENT_MEAT_PIGSKIN
            elif is_wanted and pref not in SUPPLY_LOOT_PREFABS:
                lkind = LOOT_WANTED_MOB_DROP
            else:
                lkind = LOOT_SUPPLY

            can_see_l = bool(lt.get("can_see", lt.get("vis", True)))
            has_room = bool(lt.get("has_room", inv_free_slots > 0 or bool(lt.get("stackable", False))))
            can_pickup_now = bool(
                lt.get("can_pickup_now")
                if lt.get("can_pickup_now") is not None
                else (can_see_l and dist <= LOOT_INTERACT_RANGE and has_room)
            )
            edible = bool(
                lt.get("edible_by_mobs")
                if lt.get("edible_by_mobs") is not None
                else (pref in MOB_EDIBLE_LOOT_PREFABS)
            )
            meat_edible = bool(
                lt.get("meat_edible")
                if lt.get("meat_edible") is not None
                else (pref in MEAT_AGGRO_PREFABS)
            )
            if lt.get("contested_by_mob") is not None:
                contested = bool(lt["contested_by_mob"])
            else:
                contested = False
                for m in top_mobs:
                    if m["is_sleeping"]:
                        continue
                    sp = m["species_id"]
                    md = math.hypot(m["x"] - lx, m["z"] - lz)
                    # Build 768999 (#271/#276) 3-way diet + contested-loot parity:
                    # - monkey_normal (24): unaggroed <=10u steals ANY loose item (incl. non-edible gear)
                    # - werepig (7): omnivore edible <=10u even while aggroed/targeting
                    # - pigman (9): omnivore edible & unaggroed <=10u
                    # - spider* (0..4): carnivore meat_edible & unaggroed <=10u
                    # - hound* (10..12): carnivore meat_edible & unaggroed <=30u
                    # - monkey_nightmare (25): never steals
                    if sp == 24 and (not m["targeting_player"]) and md <= 10.0:
                        contested = True
                        break
                    if sp == 7 and edible and md <= 10.0:
                        contested = True
                        break
                    if sp == 9 and edible and (not m["targeting_player"]) and md <= 10.0:
                        contested = True
                        break
                    if sp in (0, 1, 2, 3, 4) and meat_edible and (not m["targeting_player"]) and md <= 10.0:
                        contested = True
                        break
                    if sp in (10, 11, 12) and meat_edible and (not m["targeting_player"]) and md <= 30.0:
                        contested = True
                        break
            if lt.get("in_fire_danger") is not None:
                in_fire = bool(lt["in_fire_danger"])
            else:
                in_fire = any(math.hypot(fx - lx, fz - lz) <= 3.5 for fx, fz in fire_positions)

            first_lt = self.loot_first_seen.setdefault(l_guid, t)
            l_age = float(lt["age_s"]) if lt.get("age_s") is not None else max(0.0, t - first_lt)

            seen_loot_guids.add(l_guid)
            final_urgent = is_urgent if has_explicit_urgent else (is_urgent or lkind == LOOT_URGENT_MEAT_PIGSKIN)
            final_wanted = is_wanted if has_explicit_wanted else (
                is_wanted or lkind in (LOOT_DROPPED_GEAR, LOOT_URGENT_MEAT_PIGSKIN, LOOT_WANTED_MOB_DROP)
            )
            loot_records.append(
                {
                    "guid": l_guid,
                    "prefab": pref,
                    "kind_id": lkind,
                    "x": lx,
                    "z": lz,
                    "dist": dist,
                    "is_urgent": final_urgent,
                    "is_wanted": final_wanted,
                    "can_pickup_now": can_pickup_now,
                    "contested_by_mob": contested,
                    "edible_by_mobs": edible,
                    "in_fire_danger": in_fire,
                    "age_s": l_age,
                }
            )

        for k in list(self.loot_first_seen.keys()):
            if k not in seen_loot_guids:
                self.loot_first_seen.pop(k, None)

        loot_records.sort(
            key=lambda r: (r["kind_id"], round(r["dist"], 6), _guid_sort_key(r["guid"]))
        )
        top_loot = loot_records[:MAX_LOOT]
        wanted_loot_rem = (
            int(goal["wanted_loot_rem"])
            if goal.get("wanted_loot_rem") is not None
            else sum(1 for r in loot_records if r["is_urgent"] or r["is_wanted"])
        )

        # -------------------------------------------------------------------
        # Assemble exact 948-float flat observation tensor (`combat_v2`)
        # -------------------------------------------------------------------
        obs = np.zeros((OBS_DIM,), dtype=np.float32)

        # Block 1: self_state[68] (offsets 0..68)
        obs[SELF_OFFSET + 0] = max(0.0, min(1.0, hp / WILSON_MAX_HP))
        obs[SELF_OFFSET + 1] = max(0.0, min(1.0, hun / WILSON_MAX_HUNGER))
        obs[SELF_OFFSET + 2] = max(0.0, min(1.0, san / WILSON_MAX_SANITY))
        obs[SELF_OFFSET + 3] = max(-1.0, min(1.0, pvx / 8.0))
        obs[SELF_OFFSET + 4] = max(-1.0, min(1.0, pvz / 8.0))
        obs[SELF_OFFSET + 5] = math.cos(p_rot_rad)
        obs[SELF_OFFSET + 6] = math.sin(p_rot_rad)
        obs[SELF_OFFSET + 7] = max(0.0, min(2.0, move_speed_mult))
        obs[SELF_OFFSET + 8] = 1.0 if p_moving else 0.0
        obs[SELF_OFFSET + 9] = 1.0 if p_busy else 0.0
        obs[SELF_OFFSET + 10] = 1.0 if p_attacking else 0.0
        obs[SELF_OFFSET + 11] = max(0.0, min(1.0, self.swing_elapsed / 0.5))
        obs[SELF_OFFSET + 12] = 1.0 if p_flinching else 0.0
        obs[SELF_OFFSET + 13] = 1.0 if p_crafting else 0.0

        obs[SELF_OFFSET + 14] = 1.0 if on_road else 0.0
        obs[SELF_OFFSET + 15] = 1.0 if on_web else 0.0
        obs[SELF_OFFSET + 16] = 1.0 if in_light else 0.0
        obs[SELF_OFFSET + 17] = light_val
        obs[SELF_OFFSET + 18] = max(0.0, min(4.0, self.glow_rem / GLOWBERRY_DURATION_SECS))
        obs[SELF_OFFSET + 19] = 1.0 if needs_light else 0.0
        obs[SELF_OFFSET + 20] = max(0.0, min(1.0, self.dark_elapsed / 10.0))
        obs[SELF_OFFSET + 21] = 1.0 if taking_fire_dmg else 0.0
        obs[SELF_OFFSET + 22] = wetness_pct
        obs[SELF_OFFSET + 23] = 1.0 if (p_electrocuted or p_frozen) else 0.0
        obs[SELF_OFFSET + 24] = 1.0 if carrying_meat else 0.0
        obs[SELF_OFFSET + 25] = 1.0 if in_cold_chill else 0.0

        obs[SELF_OFFSET + 26 + w_role] = 1.0
        obs[SELF_OFFSET + 30] = max(0.0, min(2.0, eq_dmg / 60.0))
        obs[SELF_OFFSET + 31] = max(0.0, min(1.0, eq_uses_pct))
        obs[SELF_OFFSET + 32] = max(0.0, min(1.0, min(eq_hits_rem, 50) / 50.0))
        obs[SELF_OFFSET + 33] = max(-1.0, min(2.0, (eq_range - 2.0) / 2.0))
        obs[SELF_OFFSET + 34] = 1.0 if eq_ignites else 0.0
        obs[SELF_OFFSET + 35] = max(0.0, min(2.0, eq_san_drain / 60.0))

        obs[SELF_OFFSET + 36] = max(0.0, min(2.0, best_inv_dmg / 60.0))
        obs[SELF_OFFSET + 37] = max(0.0, min(1.0, min(best_inv_hits, 50) / 50.0))
        obs[SELF_OFFSET + 38] = max(-1.0, min(1.0, (best_inv_dmg - eq_dmg) / 60.0))
        obs[SELF_OFFSET + 39] = max(0.0, min(2.0, backup_melee_cnt / 4.0))
        obs[SELF_OFFSET + 40] = 1.0 if has_speed_item else 0.0
        obs[SELF_OFFSET + 41] = max(0.0, min(1.0, speed_item_bonus))

        obs[SELF_OFFSET + 42] = max(0.0, min(1.0, head_abs))
        obs[SELF_OFFSET + 43] = head_dur_pct
        obs[SELF_OFFSET + 44] = max(0.0, min(1.0, body_abs))
        obs[SELF_OFFSET + 45] = body_dur_pct
        obs[SELF_OFFSET + 46] = max(head_abs if head_dur_pct > 0.0 else 0.0, body_abs if body_dur_pct > 0.0 else 0.0)
        obs[SELF_OFFSET + 47] = max(0.0, min(2.0, spare_head_cnt / 4.0))
        obs[SELF_OFFSET + 48] = max(0.0, min(1.0, best_spare_head_abs))
        obs[SELF_OFFSET + 49] = max(0.0, min(2.0, spare_body_cnt / 4.0))
        obs[SELF_OFFSET + 50] = max(0.0, min(1.0, best_spare_body_abs))

        obs[SELF_OFFSET + 51] = 1.0 if slurper_on_head else 0.0
        obs[SELF_OFFSET + 52] = 1.0 if wearing_backpack else 0.0
        obs[SELF_OFFSET + 53] = 1.0 if has_lantern_carried else 0.0
        obs[SELF_OFFSET + 54] = max(0.0, min(1.0, lantern_pct))
        obs[SELF_OFFSET + 55] = max(0.0, min(2.0, torch_cnt / 4.0))
        obs[SELF_OFFSET + 56] = 1.0 if torch_skill else 0.0
        obs[SELF_OFFSET + 57] = max(0.0, min(1.0, panflute_uses / 10.0))
        obs[SELF_OFFSET + 58] = max(0.0, min(2.0, quick_heal_cnt / 10.0))
        obs[SELF_OFFSET + 59] = max(0.0, min(2.0, slow_heal_cnt / 10.0))
        obs[SELF_OFFSET + 60] = max(0.0, min(2.0, glow_cnt / 4.0))
        obs[SELF_OFFSET + 61] = max(0.0, min(2.0, bulb_cnt / 20.0))
        obs[SELF_OFFSET + 62] = 1.0 if can_craft_torch else 0.0
        obs[SELF_OFFSET + 63] = 1.0 if can_craft_head_armor else 0.0
        obs[SELF_OFFSET + 64] = 1.0 if can_craft_body_armor else 0.0
        obs[SELF_OFFSET + 65] = 1.0 if can_craft_weapon else 0.0
        obs[SELF_OFFSET + 66] = max(0.0, min(1.0, inv_free_slots / 15.0))
        obs[SELF_OFFSET + 67] = max(0.0, min(2.0, best_craft_weapon_dmg / 60.0))
        obs[SELF_OFFSET + 68] = 1.0 if is_insulated else 0.0

        # Block 2: goal_cond[16] (offsets 69..85)
        obs[GOAL_OFFSET + mode_id] = 1.0
        obs[GOAL_OFFSET + 4] = flee_dx
        obs[GOAL_OFFSET + 5] = flee_dz
        obs[GOAL_OFFSET + 6] = 1.0 if has_flee else 0.0
        obs[GOAL_OFFSET + 7] = 1.0 if bool(target_id_set) else 0.0
        obs[GOAL_OFFSET + 8] = 1.0 if allow_panflute else 0.0
        obs[GOAL_OFFSET + 9] = 1.0 if allow_craft else 0.0
        obs[GOAL_OFFSET + 10] = 1.0 if preserve_backpack else 0.0
        obs[GOAL_OFFSET + 11] = 1.0 if heal_allowed else 0.0
        obs[GOAL_OFFSET + 12] = time_budget_rem
        obs[GOAL_OFFSET + 13] = 1.0 if loot_mode_urgent else 0.0
        obs[GOAL_OFFSET + 14] = 1.0 if loot_mode_wanted else 0.0
        obs[GOAL_OFFSET + 15] = max(0.0, min(1.0, min(wanted_loot_rem, 8) / 8.0))

        # Block 3: mob_tokens[16, 32] (offsets 84..596)
        slot_guids: list[Optional[str]] = [None] * MAX_MOBS
        slot_species: list[int] = [-1] * MAX_MOBS
        for k, m in enumerate(top_mobs):
            slot_guids[k] = m["guid"]
            slot_species[k] = m["species_id"]
            b = MOB_OFFSET + k * MOB_FEAT_DIM
            obs[b + 0] = 1.0
            obs[b + 1] = float(m["species_id"])
            obs[b + 2] = (m["x"] - px) / 25.0
            obs[b + 3] = (m["z"] - pz) / 25.0
            obs[b + 4] = m["dist"] / 25.0
            obs[b + 5] = max(-1.0, min(1.0, m["vx"] / 18.0))
            obs[b + 6] = max(-1.0, min(1.0, m["vz"] / 18.0))
            obs[b + 7] = m["fcos"]
            obs[b + 8] = m["fsin"]
            obs[b + 9] = m["fdot"]
            obs[b + 10] = m["phys_r"] / 2.5
            obs[b + 11] = 1.0 if m["is_goal_target"] else 0.0
            obs[b + 12] = 1.0 if m["targeting_player"] else 0.0
            obs[b + 13] = 1.0 if m["hostile"] else 0.0
            obs[b + 14] = 1.0 if m["can_attack"] else 0.0
            obs[b + 15] = 1.0 if m["can_see"] else 0.0
            obs[b + 16 + m["u_anim"]] = 1.0
            obs[b + 26] = max(0.0, min(2.0, m["state_elapsed"] / 4.0))
            obs[b + 27] = 1.0 if m["is_attack_tag"] else 0.0
            obs[b + 28] = 1.0 if m["is_burning"] else 0.0
            obs[b + 29] = 1.0 if m["is_sleeping"] else 0.0
            obs[b + 30] = 1.0 if m["is_variant_special"] else 0.0
            obs[b + 31] = 1.0 if m["in_melee_range"] else 0.0
            obs[b + 32] = max(0.0, min(2.0, m["secs_since_last_attack"] / 6.0))

        # Block 4: hazard_tokens[12, 16] (offsets 596..788)
        hazard_kinds: list[int] = [-1] * MAX_HAZARDS
        for k, h in enumerate(top_hazards):
            hazard_kinds[k] = h["kind_id"]
            b = HAZARD_OFFSET + k * HAZARD_FEAT_DIM
            obs[b + 0] = 1.0
            obs[b + 1] = float(h["kind_id"])
            obs[b + 2] = (h["x"] - px) / 25.0
            obs[b + 3] = (h["z"] - pz) / 25.0
            obs[b + 4] = h["dist"] / 25.0
            obs[b + 5] = max(-1.0, min(1.0, h["vx"] / 30.0))
            obs[b + 6] = max(-1.0, min(1.0, h["vz"] / 30.0))
            obs[b + 7] = max(0.0, min(2.0, h["r"] / 10.0))
            obs[b + 8] = 1.0 if h["is_damaging"] else 0.0
            obs[b + 9] = 1.0 if h["is_light_source"] else 0.0
            obs[b + 10] = 1.0 if h["is_interactable"] else 0.0
            obs[b + 11] = 1.0 if h["is_active_or_landed"] else 0.0
            obs[b + 12] = max(0.0, min(2.0, h["age_secs"] / 5.0))
            obs[b + 13] = 1.0 if h["can_see"] else 0.0
            obs[b + 14] = 1.0 if h["is_destructible"] else 0.0
            obs[b + 15] = 0.0

        # Block 5: loot_tokens[8, 12] (offsets 788..884)
        loot_guids: list[Optional[str]] = [None] * MAX_LOOT
        loot_prefabs: list[Optional[str]] = [None] * MAX_LOOT
        loot_kinds: list[int] = [-1] * MAX_LOOT
        loot_urgent_flags: list[bool] = [False] * MAX_LOOT
        loot_wanted_flags: list[bool] = [False] * MAX_LOOT
        for k, lt in enumerate(top_loot):
            loot_guids[k] = lt["guid"]
            loot_prefabs[k] = lt["prefab"]
            loot_kinds[k] = lt["kind_id"]
            loot_urgent_flags[k] = bool(lt["is_urgent"])
            loot_wanted_flags[k] = bool(lt["is_wanted"])
            b = LOOT_OFFSET + k * LOOT_FEAT_DIM
            obs[b + 0] = 1.0
            obs[b + 1] = float(lt["kind_id"])
            obs[b + 2] = (lt["x"] - px) / 25.0
            obs[b + 3] = (lt["z"] - pz) / 25.0
            obs[b + 4] = lt["dist"] / 25.0
            obs[b + 5] = 1.0 if lt["is_urgent"] else 0.0
            obs[b + 6] = 1.0 if lt["is_wanted"] else 0.0
            obs[b + 7] = 1.0 if lt["can_pickup_now"] else 0.0
            obs[b + 8] = 1.0 if lt["contested_by_mob"] else 0.0
            obs[b + 9] = 1.0 if lt["edible_by_mobs"] else 0.0
            obs[b + 10] = 1.0 if lt["in_fire_danger"] else 0.0
            obs[b + 11] = max(0.0, min(2.0, lt["age_s"] / 10.0))

        # Block 6: rays_16[16, 4] (offsets 884..948)
        live_rays = _parse_live_rays16(p)
        if live_rays is not None:
            rays = live_rays
        else:
            holding_lit = (hands == "lantern" and lantern_pct > 0.0) or (
                hands == "torch" and torch_cnt > 0 and hands_pct > 0.0
            )
            ray_lights = list(lights_for_rays)
            if not holding_lit:
                if slurper_on_head:
                    ray_lights.append((px, pz, 3.0))
                if wearing_yellowamulet:
                    ray_lights.append((px, pz, YELLOWAMULET_LIGHT_RADIUS))
                if self.glow_rem > 0.0:
                    glow_r = GLOWBERRY_MAX_RADIUS * max(0.0, min(1.0, self.glow_rem / GLOWBERRY_DURATION_SECS))
                    if glow_r > 0.0:
                        ray_lights.append((px, pz, glow_r))
            rays = compute_rays_16(
                px,
                pz,
                solid_obstacles=solid_obstacles_for_rays,
                web_zones=web_zones_for_rays,
                lights=ray_lights,
                on_web_now=on_web,
                always_lit=(not needs_light) or holding_lit,
            )
        obs[RAY_OFFSET : RAY_OFFSET + NUM_RAYS * RAY_FEAT_DIM] = rays.reshape(-1)

        # -------------------------------------------------------------------
        # Exact Legality Masks (`move_mask[17]`, `verb_mask[44]`)
        # -------------------------------------------------------------------
        mmask = np.ones((MOVE_ACTIONS,), dtype=np.uint8) if alive else np.zeros((MOVE_ACTIONS,), dtype=np.uint8)
        vmask = np.zeros((VERB_ACTIONS,), dtype=np.uint8)
        if alive:
            vmask[V_NONE] = 1
            can_inst = not p_busy
            can_item = (not p_busy) and (not p_attacking)

            # 1..5: Abstract weapon, speed item, armor & slurper detach
            has_better_or_fresh_weapon = (
                best_inv_dmg > 0.0
                and (
                    w_role != HANDS_ROLE_MELEE
                    or best_inv_dmg > eq_dmg + 0.5
                    or (best_inv_dmg >= eq_dmg - 0.5 and eq_hits_rem <= 5 and best_inv_hits > eq_hits_rem + 5)
                )
            )
            if can_inst and has_better_or_fresh_weapon:
                vmask[V_EQUIP_BEST_WEAPON] = 1
            if can_inst and inv_best_speed_mult > w_spd + 0.01:
                vmask[V_EQUIP_SPEED_ITEM] = 1
            if (
                can_inst
                and (not slurper_on_head)
                and (not (head_insulated and body_dur_pct > 0.0))
                and spare_head_cnt > 0
                and (
                    head_dur_pct <= 0.0
                    or best_spare_head_abs > head_abs + 0.01
                    or (
                        best_spare_head_abs >= head_abs - 0.01
                        and head_dur_pct < 0.25
                        and best_spare_head_pct > head_dur_pct + 0.15
                    )
                )
            ):
                vmask[V_EQUIP_BEST_HEAD_ARMOR] = 1
            if (
                can_inst
                and spare_body_cnt > 0
                and ((not preserve_backpack) or head_dur_pct <= 0.0 or (not wearing_backpack))
                and (not ((wearing_yellowamulet or body_insulated) and head_dur_pct > 0.0))
                and (
                    body_dur_pct <= 0.0
                    or best_spare_body_abs > body_abs + 0.01
                    or (
                        best_spare_body_abs >= body_abs - 0.01
                        and body_dur_pct < 0.25
                        and best_spare_body_pct > body_dur_pct + 0.15
                    )
                )
            ):
                vmask[V_EQUIP_BEST_BODY_ARMOR] = 1
            if can_inst and slurper_on_head:
                vmask[V_DETACH_HEAD] = 1

            # 6..12: Light management
            if can_inst and has_lantern_carried and lantern_pct > 0.0 and hands != "lantern":
                vmask[V_EQUIP_LANTERN] = 1
            if can_inst and torch_cnt > 0 and hands != "torch":
                vmask[V_EQUIP_TORCH] = 1
            if can_inst and has_lantern_carried and lantern_pct > 0.0 and (not has_ground_lantern_any):
                vmask[V_DROP_LANTERN] = 1
            if can_inst and near_vis_lantern and inv_free_slots > 0:
                vmask[V_PICKUP_LANTERN] = 1
            if can_item and torch_skill and torch_cnt > 0:
                vmask[V_TOSS_TORCH] = 1
            if can_item and near_vis_torch:
                vmask[V_PICKUP_TORCH] = 1
            carried_needs_fuel = has_lantern_carried and lantern_pct < 0.995
            if can_item and bulb_cnt > 0 and (carried_needs_fuel or near_lit_gl_needs_fuel):
                vmask[V_REFUEL_LANTERN] = 1

            # 13..16: Consumables & Pan Flute
            if can_item and glow_cnt > 0:
                vmask[V_EAT_GLOWBERRY] = 1
            if can_item and heal_allowed and hp < 148.0 and quick_heal_cnt > 0:
                vmask[V_EAT_HEAL_QUICK] = 1
            if can_item and heal_allowed and hp < 148.0 and slow_heal_cnt > 0:
                vmask[V_EAT_HEAL_MEAT] = 1
            if can_inst and allow_panflute and panflute_uses > 0:
                has_sleepable_mob = any(
                    (not m["is_sleeping"])
                    and m["dist"] <= PANFLUTE_RANGE
                    and is_panflute_susceptible(m["species_id"], m["ent"])
                    for m in top_mobs
                )
                if has_sleepable_mob:
                    vmask[V_PLAY_PANFLUTE] = 1

            # 17..19: Abstract field crafting
            if can_item and allow_craft and can_craft_torch:
                vmask[V_CRAFT_TORCH] = 1
            can_body_craft_now = (
                can_craft_body_armor
                and ((not preserve_backpack) or head_dur_pct <= 0.0 or (not wearing_backpack))
                and (not ((wearing_yellowamulet or body_insulated) and head_dur_pct > 0.0))
            )
            if can_item and allow_craft and (can_craft_head_armor or can_body_craft_now):
                vmask[V_CRAFT_ARMOR] = 1
            if can_item and allow_craft and can_craft_weapon:
                vmask[V_CRAFT_WEAPON] = 1

            # 20..35: Pointer ATTACK_SLOT_0..15
            if (not p_busy) and (mode_id != GOAL_EVADE_AND_ESCAPE):
                for k, m in enumerate(top_mobs):
                    if not (m["can_attack"] and m["can_see"]):
                        continue
                    if m["species_id"] == SPECIES_NAME_TO_ID["monkey_normal"] and not m["is_goal_target"]:
                        continue
                    if mode_id == GOAL_DEFEND_ONLY:
                        if not (m["targeting_player"] or m["hostile"] or m["is_goal_target"]):
                            continue
                    vmask[ATTACK_SLOT_OFFSET + k] = 1

            # 36..43: Pointer PICKUP_LOOT_0..7 (`pending_interact <= 8u` -> `6t` `doshortaction`)
            if can_item:
                for k, lt in enumerate(top_loot):
                    if not lt["can_pickup_now"]:
                        continue
                    eligible = (
                        lt["kind_id"] == LOOT_DROPPED_GEAR
                        or (lt["is_urgent"] and loot_mode_urgent)
                        or (lt["is_wanted"] and loot_mode_wanted)
                    )
                    if eligible:
                        vmask[LOOT_SLOT_OFFSET + k] = 1

        self.prev_t = t
        self.prev_px = px
        self.prev_pz = pz
        self.prev_glow_cnt = glow_cnt
        self.prev_torch_cnt = torch_cnt

        return CombatFrameObsResult(
            obs=obs,
            move_mask=mmask,
            verb_mask=vmask,
            slot_guids=slot_guids,
            slot_species=slot_species,
            px=px,
            pz=pz,
            mode_id=mode_id,
            recorded_torches=recorded_torches,
            loot_guids=loot_guids,
            loot_prefabs=loot_prefabs,
            loot_kinds=loot_kinds,
            loot_urgent=loot_urgent_flags,
            loot_wanted=loot_wanted_flags,
            hazard_kinds=hazard_kinds,
            timestamp=t,
        )
