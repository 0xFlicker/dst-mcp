"""Arena dataset & real-environment patch builder for `sim/dst-combat-sim`.

Builds a strictly split-disjoint Train / Val / Locked Test combat arena bank
under `.local/combat_arenas/` (`train.bin`, `val.bin`, `test.bin`, `manifest.json`)
combining three complementary sources:

1. `map_dataset_10k` (source=0): Real 16x16-tile (64x64 world-unit) cutouts
   sampled strictly from `.local/map_dataset/splits.json` (`train`/`val`/`test`
   map IDs never cross splits), covering surface coasts, roads, forests, rocky
   fields, savannas, swamps, pig villages, spider nests, and cave mud, fungal,
   stalagmites, ruins rooms, narrow labyrinth bridges, and bunny villages.
2. `worldgen_save` (source=1): Real sub-tile entity obstacle/light/web patches
   parsed directly from fresh offline `dontstarve_dedicated_server_nullrenderer`
   Surface and Caves saves using strictly partitioned world IDs per split, then
   immediately deleting all temporary raw saves.
3. `procedural_benchmark` (source=2): Clean controlled benchmark arenas
   (open flat field matching `combat-trial`, open field + campfire, coastal
   peninsula, dense forest grove, ruins pillar room, narrow labyrinth webbed
   bridge, cave stalagmite corridor) for reproducible single/group/wave evals.

All obstacle, light, and spiderweb creep radii are clean-room numeric constants
matching DST build 768736 physics. No Klei source code is copied or committed.

Binary format (`DSTCA001`, little-endian, zero-allocation loadable in Rust):
  - Header (64 bytes):
      magic[8]="DSTCA001", version:u32=1, split:u32,
      num_arenas:u32, num_obstacles:u32, num_lights:u32, num_webs:u32,
      num_spawns:u32, arena_stride:u32=1600, obstacle_stride:u32=16,
      light_stride:u32=16, web_stride:u32=16, spawn_stride:u32=16,
      reserved[8]=0
  - ArenaRecord[num_arenas] (1600 bytes each, 8-byte aligned, #[repr(C)]):
      id:u32, split:u8, shard:u8, source:u8, archetype:u8,
      size_u:f32=64.0, grid_res:f32=1.0, origin_x:f32=-32.0, origin_z:f32=-32.0,
      passable_frac:f32, source_world_id:u32,
      obs_offset:u32, obs_count:u32, light_offset:u32, light_count:u32,
      web_offset:u32, web_count:u32, spawn_offset:u32, spawn_count:u32,
      passable_grid:[u64; 64], road_grid:[u64; 64], web_grid:[u64; 64]
  - ObstacleRec[num_obstacles] (16 bytes: x:f32, z:f32, radius:f32, kind:u8, flags:u8, reserved:u16)
  - LightRec[num_lights]       (16 bytes: x:f32, z:f32, radius:f32, kind:u8, flags:u8, reserved:u16)
  - WebRec[num_webs]           (16 bytes: x:f32, z:f32, radius:f32, kind:u8, flags:u8, reserved:u16)
  - SpawnRec[num_spawns]       (16 bytes: x:f32, z:f32, clearance:f32, role:u8, flags:u8, reserved:u16)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import hashlib
import json
import math
import os
import queue
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure repository root is importable when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from map_model._lifecycle import (
    ensure_win32_process_job,
    is_shutting_down,
    poll_child_process,
    spawn_child_process,
    stop_child_process,
    terminate_registered_children,
)
from map_model.generate_maps import resolve_dst_server_bin
from map_model.parse_save import (
    _RE_ENT_BLOCK,
    _RE_MAP_FN,
    _RE_NUM_PAIR,
    _RE_PREFAB,
    _RE_TOP_FIELD,
    _extract_balanced_braces,
    _parse_tiles,
    _parse_topology_biomes,
    _strip_nested_braces,
    load_parsed_map,
)
from map_model.taxonomy import (
    OCEAN_COASTAL_TILES,
    TAXONOMY_HASH,
    TILE_SIZE_WORLD,
    get_shard_spec,
    is_tile_passable,
)

# ---------------------------------------------------------------------------
# Binary format constants & enums
# ---------------------------------------------------------------------------
MAGIC = b"DSTCA001"
FORMAT_VERSION = 1
HEADER_STRUCT = struct.Struct("<8s12I8s")
ARENA_HEADER_STRUCT = struct.Struct("<IBBBBfffffI8I")
SUBREC_STRUCT = struct.Struct("<fffBBH")
GRID_ROWS_STRUCT = struct.Struct("<64Q")

HEADER_SIZE = HEADER_STRUCT.size  # 64
ARENA_STRIDE = ARENA_HEADER_STRUCT.size + 3 * GRID_ROWS_STRUCT.size  # 1600
SUBREC_STRIDE = SUBREC_STRUCT.size  # 16

ARENA_SIZE_U = 64.0
GRID_RES_U = 1.0
GRID_DIM = 64
PATCH_TILES = 16  # 16 * 4.0u = 64.0u
ORIGIN_X = -32.0
ORIGIN_Z = -32.0

WORLD_TILE_ROAD = 2
WORLD_TILE_WEB = 9

WILSON_PHYS_RADIUS = 0.5
MIN_SPAWN_CLEARANCE = 1.5
MIN_LCC_CELLS = 320
MIN_LCC_DIAMETER = 16.0
MIN_SPAWN_POINTS = 4
MAX_SPAWN_POINTS = 16
SPAWN_MIN_SEP = 6.0

SPLIT_NAMES: Tuple[str, ...] = ("train", "val", "test")
SPLIT_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(SPLIT_NAMES)}

SHARD_NAMES: Tuple[str, ...] = ("surface", "caves")
SHARD_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(SHARD_NAMES)}

SOURCE_NAMES: Tuple[str, ...] = ("map_dataset_10k", "worldgen_save", "procedural_benchmark")
SOURCE_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(SOURCE_NAMES)}

ARCHETYPE_NAMES: Tuple[str, ...] = (
    # Surface (0..8)
    "surface_open_field",
    "surface_coast",
    "surface_road",
    "surface_forest",
    "surface_rocky",
    "surface_savanna",
    "surface_swamp",
    "surface_pig_village",
    "surface_spider_nest",
    # Caves (9..14)
    "caves_mud",
    "caves_fungal",
    "caves_stalagmite",
    "caves_ruins_room",
    "caves_labyrinth_bridge",
    "caves_bunny_village",
)
ARCHETYPE_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(ARCHETYPE_NAMES)}

# Obstacle kinds
OBS_TREE = 0
OBS_ROCK = 1
OBS_PILLAR = 2
OBS_STRUCTURE = 3
OBS_STATUE_WALL = 4
OBS_POND = 5
OBS_SMALL_BLOCKER = 6

OBSTACLE_KIND_NAMES: Tuple[str, ...] = (
    "tree",
    "rock",
    "pillar",
    "structure",
    "statue_wall",
    "pond",
    "small_blocker",
)

# Obstacle bitflags
OBS_FLAG_DESTRUCTIBLE = 1 << 0
OBS_FLAG_CHARGE_BARRIER = 1 << 1
OBS_FLAG_WATER_HAZARD = 1 << 2
OBS_FLAG_SMALL_OBSTACLE = 1 << 3
OBS_FLAG_SPAWNER = 1 << 4
OBS_FLAG_NON_SOLID = 1 << 5

OBSTACLE_FLAG_BITS: Dict[str, int] = {
    "destructible": OBS_FLAG_DESTRUCTIBLE,
    "charge_barrier": OBS_FLAG_CHARGE_BARRIER,
    "water_hazard": OBS_FLAG_WATER_HAZARD,
    "small_obstacle": OBS_FLAG_SMALL_OBSTACLE,
    "spawner": OBS_FLAG_SPAWNER,
    "non_solid": OBS_FLAG_NON_SOLID,
}

# Light kinds
LIGHT_FLOWER_SINGLE = 0
LIGHT_FLOWER_MULTI = 1
LIGHT_NIGHTMARELIGHT = 2
LIGHT_NIGHTMAREFISSURE = 3
LIGHT_CAMPFIRE = 4
LIGHT_PIGTORCH = 5
LIGHT_LAVA_POND = 6
LIGHT_MUSHTREE = 7
LIGHT_WORMLIGHT = 8
LIGHT_CAVELIGHT = 9

LIGHT_KIND_NAMES: Tuple[str, ...] = (
    "flower_cave_single",
    "flower_cave_multi",
    "nightmarelight",
    "nightmarefissure",
    "campfire",
    "pigtorch",
    "lava_pond",
    "mushtree_glow",
    "wormlight_plant",
    "cavelight",
)

LIGHT_FLAG_ALWAYS_ON = 1 << 0
LIGHT_FLAG_FLOWER_CYCLE = 1 << 1
LIGHT_FLAG_NIGHTMARE_CYCLE = 1 << 2

LIGHT_FLAG_BITS: Dict[str, int] = {
    "always_on": LIGHT_FLAG_ALWAYS_ON,
    "flower_cycle": LIGHT_FLAG_FLOWER_CYCLE,
    "nightmare_cycle": LIGHT_FLAG_NIGHTMARE_CYCLE,
}

# Web kinds & flags
WEB_SPIDERDEN = 0
WEB_SPIDERHOLE = 1
WEB_DROPPERWEB = 2
WEB_TURF = 3

WEB_KIND_NAMES: Tuple[str, ...] = (
    "spiderden_creep",
    "spiderhole_creep",
    "dropperweb_creep",
    "web_turf",
)

WEB_FLAG_TRIGGERS_SPAWN = 1 << 0

# Spawn roles & flags
SPAWN_ROLE_ANY = 0
SPAWN_ROLE_MOB = 1
SPAWN_ROLE_ANCHOR = 2

SPAWN_ROLE_NAMES: Tuple[str, ...] = ("player_or_any", "mob_spawn", "anchor_center")

SPAWN_FLAG_ON_ROAD = 1 << 0
SPAWN_FLAG_ON_WEB = 1 << 1
SPAWN_FLAG_IN_LIGHT = 1 << 2

SPAWN_FLAG_BITS: Dict[str, int] = {
    "on_road": SPAWN_FLAG_ON_ROAD,
    "on_web": SPAWN_FLAG_ON_WEB,
    "in_light": SPAWN_FLAG_IN_LIGHT,
}

# ---------------------------------------------------------------------------
# Clean-room DST build 768736 prefab physics, light, and web tables
# ---------------------------------------------------------------------------
# Each obstacle spec: prefab -> (radius_u, kind, flags)
PREFAB_OBSTACLES: Dict[str, Tuple[float, int, int]] = {
    # Trees
    "evergreen": (0.25, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "evergreen_sparse": (0.25, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "deciduoustree": (0.25, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "twiggytree": (0.25, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "marsh_tree": (0.25, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "cave_banana_tree": (0.25, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "mushtree_tall": (0.25, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "mushtree_medium": (0.25, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "mushtree_small": (0.25, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "mushtree_moon": (0.25, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "tree_rock1": (0.25, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "tree_rock2": (0.25, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "driftwood_tall": (0.25, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "driftwood_small1": (1.00, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "driftwood_small2": (1.00, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "moon_tree": (0.50, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "moon_tree_short": (0.50, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "moon_tree_normal": (0.50, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "moon_tree_tall": (0.50, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "palmconetree_short": (0.50, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "palmconetree_normal": (0.50, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "palmconetree_tall": (0.50, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    "livingtree": (0.75, OBS_TREE, OBS_FLAG_DESTRUCTIBLE),
    # Rocks, boulders, stalagmites, rubble
    "rock1": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "rock2": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "rock_flintless": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "rock_flintless_med": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "rock_flintless_low": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "rock_moon": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "rock_ice": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "moonglass_rock": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "rock_petrified_tree": (0.65, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "rock_petrified_tree_short": (0.25, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "rock_petrified_tree_old": (0.25, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "rock_petrified_tree_tall": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "stalagmite": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "stalagmite_full": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "stalagmite_med": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "stalagmite_low": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "stalagmite_tall": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "stalagmite_tall_full": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "stalagmite_tall_med": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "stalagmite_tall_low": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "cavein_boulder": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "rubble": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "rubble_med": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "rubble_low": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "rubble1": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "rubble2": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "chessjunk": (1.20, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "chessjunk1": (1.20, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "chessjunk2": (1.20, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "chessjunk3": (1.20, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "chessjunk_spawner": (1.20, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "junk_pile": (1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE),
    "junk_pile_big": (3.60, OBS_ROCK, 0),
    # Pillars (note: pillar_stalactite has NOBLOCK in DST and is intentionally excluded)
    "pillar_ruins": (2.35, OBS_PILLAR, OBS_FLAG_CHARGE_BARRIER),
    "pillar_cave": (2.35, OBS_PILLAR, OBS_FLAG_CHARGE_BARRIER),
    "pillar_cave_rock": (2.35, OBS_PILLAR, OBS_FLAG_CHARGE_BARRIER),
    "pillar_cave_flintless": (2.35, OBS_PILLAR, OBS_FLAG_CHARGE_BARRIER),
    "pillar_algae": (2.35, OBS_PILLAR, OBS_FLAG_CHARGE_BARRIER),
    "pillar_atrium": (2.50, OBS_PILLAR, OBS_FLAG_CHARGE_BARRIER),
    "archive_pillar": (2.50, OBS_PILLAR, OBS_FLAG_CHARGE_BARRIER),
    "tentacle_pillar": (2.00, OBS_PILLAR, OBS_FLAG_CHARGE_BARRIER),
    "tentacle_pillar_atrium": (2.00, OBS_PILLAR, OBS_FLAG_CHARGE_BARRIER),
    "marblepillar": (1.00, OBS_PILLAR, OBS_FLAG_DESTRUCTIBLE),
    "basalt": (1.00, OBS_PILLAR, OBS_FLAG_CHARGE_BARRIER),
    "basalt_pillar": (1.00, OBS_PILLAR, OBS_FLAG_CHARGE_BARRIER),
    "monkeypillar": (0.60, OBS_PILLAR, OBS_FLAG_CHARGE_BARRIER),
    "daywalker_pillar": (0.95, OBS_PILLAR, OBS_FLAG_CHARGE_BARRIER),
    # Structures & spawner dens
    "pighouse": (1.00, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER),
    "rabbithouse": (1.00, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER),
    "mermhouse": (1.00, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER),
    "monkeybarrel": (1.00, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER),
    "monkeybarrel_spawner": (1.00, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER),
    "pigtorch": (0.33, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER),
    "spiderden": (0.50, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER),
    "spiderden_2": (0.50, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER),
    "spiderden_3": (0.50, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER),
    "spiderhole": (2.00, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER),
    "moonspiderden": (2.00, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER),
    "slurtlehole": (2.00, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER),
    "houndmound": (0.50, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER),
    "beehive": (0.50, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER),
    "wasphive": (0.50, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER),
    "catcoonden": (0.50, OBS_STRUCTURE, OBS_FLAG_DESTRUCTIBLE | OBS_FLAG_SPAWNER | OBS_FLAG_SMALL_OBSTACLE),
    "batcave": (1.30, OBS_STRUCTURE, OBS_FLAG_SPAWNER),
    "walrus_camp": (3.00, OBS_STRUCTURE, OBS_FLAG_SPAWNER),
    "ancient_altar": (0.80, OBS_STRUCTURE, 0),
    "ancient_altar_broken": (0.80, OBS_STRUCTURE, 0),
    "ancient_altar_spawner": (0.80, OBS_STRUCTURE, 0),
    "ancient_altar_broken_spawner": (0.80, OBS_STRUCTURE, 0),
    "pigking": (2.00, OBS_STRUCTURE, OBS_FLAG_CHARGE_BARRIER),
    "cave_entrance": (1.00, OBS_STRUCTURE, 0),
    "cave_exit": (2.00, OBS_STRUCTURE, 0),
    "resurrectionstone": (1.00, OBS_STRUCTURE, 0),
    "moonbase": (1.00, OBS_STRUCTURE, 0),
    "atrium_gate": (1.00, OBS_STRUCTURE, 0),
    "nightmarelight": (1.00, OBS_STRUCTURE, OBS_FLAG_SPAWNER),
    "tallbirdnest": (0.50, OBS_STRUCTURE, OBS_FLAG_SPAWNER | OBS_FLAG_NON_SOLID),
    # Ruins statues, walls, sculptures, rubble furniture, gravestones
    "ruins_statue_head": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_statue_head_nogem": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_statue_mage": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_statue_mage_nogem": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_statue_head_spawner": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_statue_head_nogem_spawner": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_statue_mage_spawner": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_statue_mage_nogem_spawner": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "statueharp": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "statuemaxwell": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "statue_marble": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "statue_marble_muse": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "statue_marble_pawn": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "atrium_statue": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "atrium_statue_facing": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "archive_moon_statue": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "archive_rune_statue": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "sculpture_knight": (0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "sculpture_bishop": (0.70, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "sculpture_rook": (1.575, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "statueglommer": (0.75, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "wall_ruins": (0.50, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "wall_ruins_2": (0.50, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "wall_stone": (0.50, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "wall_stone_2": (0.50, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "wall_wood": (0.50, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_table": (0.25, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_chair": (0.25, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_vase": (0.25, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_bowl": (0.25, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_plate": (0.25, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_chipbowl": (0.25, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_rubble_table": (0.25, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_rubble_chair": (0.25, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "ruins_rubble_vase": (0.25, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE),
    "gravestone": (0.50, OBS_STATUE_WALL, OBS_FLAG_NON_SOLID),
    # Ponds & water hazards
    "pond": (1.95, OBS_POND, OBS_FLAG_WATER_HAZARD),
    "pond_mos": (1.95, OBS_POND, OBS_FLAG_WATER_HAZARD),
    "pond_cave": (1.95, OBS_POND, OBS_FLAG_WATER_HAZARD),
    "lava_pond": (1.95, OBS_POND, OBS_FLAG_WATER_HAZARD),
    "oasislake": (6.00, OBS_POND, OBS_FLAG_WATER_HAZARD),
    "hotspring": (1.00, OBS_POND, OBS_FLAG_WATER_HAZARD),
    "grotto_pool_big": (3.00, OBS_POND, OBS_FLAG_WATER_HAZARD),
    "grotto_pool_small": (1.50, OBS_POND, OBS_FLAG_WATER_HAZARD),
    # Small blockers / fissures
    "cactus": (0.30, OBS_SMALL_BLOCKER, OBS_FLAG_DESTRUCTIBLE),
    "oasis_cactus": (0.30, OBS_SMALL_BLOCKER, OBS_FLAG_DESTRUCTIBLE),
    "campfire": (0.20, OBS_SMALL_BLOCKER, OBS_FLAG_SMALL_OBSTACLE),
    "firepit": (0.60, OBS_SMALL_BLOCKER, OBS_FLAG_DESTRUCTIBLE),
    "atrium_fence": (0.10, OBS_SMALL_BLOCKER, OBS_FLAG_SMALL_OBSTACLE),
    "fissure": (1.00, OBS_SMALL_BLOCKER, OBS_FLAG_SPAWNER | OBS_FLAG_NON_SOLID),
    "fissure_lower": (1.00, OBS_SMALL_BLOCKER, OBS_FLAG_SPAWNER | OBS_FLAG_NON_SOLID),
    "nightmarefissure": (1.00, OBS_SMALL_BLOCKER, OBS_FLAG_SPAWNER | OBS_FLAG_NON_SOLID),
}

# Ambient light spec: prefab -> (effective_visible_radius_u, kind, flags)
# Matches mod/modmain.lua:627 & sim/dst-ag-sim/src/config.rs flower_cave radii.
PREFAB_LIGHTS: Dict[str, Tuple[float, int, int]] = {
    "flower_cave": (8.19, LIGHT_FLOWER_SINGLE, LIGHT_FLAG_FLOWER_CYCLE),
    "flower_cave_withered": (3.50, LIGHT_FLOWER_SINGLE, LIGHT_FLAG_FLOWER_CYCLE),
    "flower_cave_double": (12.54, LIGHT_FLOWER_MULTI, LIGHT_FLAG_FLOWER_CYCLE),
    "flower_cave_triple": (12.54, LIGHT_FLOWER_MULTI, LIGHT_FLAG_FLOWER_CYCLE),
    "flower_cave_double_withered": (4.50, LIGHT_FLOWER_MULTI, LIGHT_FLAG_FLOWER_CYCLE),
    "flower_cave_triple_withered": (4.50, LIGHT_FLOWER_MULTI, LIGHT_FLAG_FLOWER_CYCLE),
    "nightmarelight": (6.00, LIGHT_NIGHTMARELIGHT, LIGHT_FLAG_NIGHTMARE_CYCLE),
    "fissure": (5.00, LIGHT_NIGHTMAREFISSURE, LIGHT_FLAG_NIGHTMARE_CYCLE),
    "fissure_lower": (5.00, LIGHT_NIGHTMAREFISSURE, LIGHT_FLAG_NIGHTMARE_CYCLE),
    "nightmarefissure": (5.00, LIGHT_NIGHTMAREFISSURE, LIGHT_FLAG_NIGHTMARE_CYCLE),
    "campfire": (5.00, LIGHT_CAMPFIRE, LIGHT_FLAG_ALWAYS_ON),
    "firepit": (5.00, LIGHT_CAMPFIRE, LIGHT_FLAG_ALWAYS_ON),
    "pigtorch": (4.00, LIGHT_PIGTORCH, LIGHT_FLAG_ALWAYS_ON),
    "lava_pond": (3.50, LIGHT_LAVA_POND, LIGHT_FLAG_ALWAYS_ON),
    "mushtree_small": (2.50, LIGHT_MUSHTREE, LIGHT_FLAG_ALWAYS_ON),
    "mushtree_medium": (3.20, LIGHT_MUSHTREE, LIGHT_FLAG_ALWAYS_ON),
    "mushtree_tall": (3.90, LIGHT_MUSHTREE, LIGHT_FLAG_ALWAYS_ON),
    "mushtree_moon": (3.20, LIGHT_MUSHTREE, LIGHT_FLAG_ALWAYS_ON),
    "wormlight_plant": (3.00, LIGHT_WORMLIGHT, LIGHT_FLAG_ALWAYS_ON),
    "cavelight": (5.00, LIGHT_CAVELIGHT, LIGHT_FLAG_ALWAYS_ON),
    "cavelight_small": (3.50, LIGHT_CAVELIGHT, LIGHT_FLAG_ALWAYS_ON),
    "cavelight_tiny": (2.00, LIGHT_CAVELIGHT, LIGHT_FLAG_ALWAYS_ON),
}

# Spiderweb ground creep spec: prefab -> (radius_u, kind, flags)
PREFAB_WEBS: Dict[str, Tuple[float, int, int]] = {
    "spiderden": (5.00, WEB_SPIDERDEN, WEB_FLAG_TRIGGERS_SPAWN),
    "spiderden_2": (9.00, WEB_SPIDERDEN, WEB_FLAG_TRIGGERS_SPAWN),
    "spiderden_3": (9.00, WEB_SPIDERDEN, WEB_FLAG_TRIGGERS_SPAWN),
    "moonspiderden": (14.00, WEB_SPIDERDEN, WEB_FLAG_TRIGGERS_SPAWN),
    "spiderhole": (5.00, WEB_SPIDERHOLE, WEB_FLAG_TRIGGERS_SPAWN),
    "dropperweb": (5.00, WEB_DROPPERWEB, WEB_FLAG_TRIGGERS_SPAWN),
}

_RE_STAGE = re.compile(r"\bstage=(\d+)")
_RE_TREESIZE = re.compile(r"\btreeSize=(\d+)")

# Mapping from 10k map_dataset POI channel name -> representative prefab for
# tile-level cutouts (exact sub-tile geometry comes from worldgen_save patches).
POI_CHANNEL_TO_PREFAB: Dict[str, str] = {
    # Surface POIs
    "poi_pigking": "pigking",
    "poi_pighouse": "pighouse",
    "poi_pigtorch": "pigtorch",
    "poi_gold_rock": "rock2",
    "poi_boulder_rock": "rock1",
    "poi_trees_evergreen": "evergreen",
    "poi_trees_deciduous": "deciduoustree",
    "poi_spiderden": "spiderden",
    "poi_tallbirdnest": "tallbirdnest",
    "poi_beehive": "beehive",
    "poi_walrus_camp": "walrus_camp",
    "poi_cave_entrance": "cave_entrance",
    "poi_clockworks": "sculpture_knight",
    "poi_moonbase": "moonbase",
    "poi_glommer": "statueglommer",
    "poi_dragonfly": "lava_pond",
    "poi_oasis": "oasislake",
    "poi_cactus": "cactus",
    "poi_gravestone": "gravestone",
    "poi_resurrectionstone": "resurrectionstone",
    # Caves POIs
    "poi_lightbulb": "flower_cave",
    "poi_glowberry": "wormlight_plant",
    "poi_ancient_altar": "ancient_altar",
    "poi_cave_banana": "cave_banana_tree",
    "poi_cave_exit": "cave_exit",
    "poi_tentacle_pillar": "tentacle_pillar",
    "poi_monkeybarrel": "monkeybarrel",
    "poi_dropperweb": "dropperweb",
    "poi_rabbithouse": "rabbithouse",
    "poi_spiderhole": "spiderhole",
    "poi_slurtlehole": "slurtlehole",
    "poi_stalagmite": "stalagmite",
    "poi_mushtree": "mushtree_medium",
    "poi_ruins_clockworks": "ruins_statue_head",
    "poi_nightmarelight": "nightmarelight",
}

# Precomputed LUT for fast vectorized tile passability
_TILE_PASSABLE_LUT = np.array([1 if is_tile_passable(i) else 0 for i in range(512)], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class ArenaRecord:
    arena_id: int
    split: int
    shard: int
    source: int
    archetype: int
    source_world_id: int
    passable_grid: np.ndarray  # uint64[64]
    road_grid: np.ndarray      # uint64[64]
    web_grid: np.ndarray       # uint64[64]
    obstacles: List[Tuple[float, float, float, int, int]] = field(default_factory=list)
    lights: List[Tuple[float, float, float, int, int]] = field(default_factory=list)
    webs: List[Tuple[float, float, float, int, int]] = field(default_factory=list)
    spawns: List[Tuple[float, float, float, int, int]] = field(default_factory=list)
    passable_frac: float = 0.0
    size_u: float = ARENA_SIZE_U
    grid_res: float = GRID_RES_U
    origin_x: float = ORIGIN_X
    origin_z: float = ORIGIN_Z
    benchmark_tag: Optional[str] = None


# ---------------------------------------------------------------------------
# Bitgrid, LCC connectivity, and spawn validation utilities
# ---------------------------------------------------------------------------
def bool_grid_to_u64(mask: np.ndarray) -> np.ndarray:
    """Pack a (64, 64) bool/uint8 grid [iz, ix] into uint64[64] where bit ix is cell (ix, iz)."""
    assert mask.shape == (GRID_DIM, GRID_DIM)
    bits = (mask != 0).astype(np.uint64)
    shifts = np.arange(GRID_DIM, dtype=np.uint64)
    return np.sum(bits << shifts[None, :], axis=1, dtype=np.uint64)


def u64_to_bool_grid(rows: np.ndarray) -> np.ndarray:
    """Unpack uint64[64] into a (64, 64) bool grid [iz, ix]."""
    assert rows.shape == (GRID_DIM,)
    shifts = np.arange(GRID_DIM, dtype=np.uint64)
    return ((rows[:, None] >> shifts[None, :]) & np.uint64(1)) != 0


def rasterize_circle_into_mask(mask: np.ndarray, lx: float, lz: float, radius: float) -> None:
    """Set cells whose centers lie within `radius` of local `(lx, lz)`."""
    if radius <= 0.0:
        return
    cx0 = max(0, int(math.floor(lx - radius - ORIGIN_X)))
    cx1 = min(GRID_DIM - 1, int(math.ceil(lx + radius - ORIGIN_X)))
    cz0 = max(0, int(math.floor(lz - radius - ORIGIN_Z)))
    cz1 = min(GRID_DIM - 1, int(math.ceil(lz + radius - ORIGIN_Z)))
    if cx1 < cx0 or cz1 < cz0:
        return
    xs = ORIGIN_X + np.arange(cx0, cx1 + 1, dtype=np.float32) + 0.5
    zs = ORIGIN_Z + np.arange(cz0, cz1 + 1, dtype=np.float32) + 0.5
    dx = xs[None, :] - lx
    dz = zs[:, None] - lz
    mask[cz0 : cz1 + 1, cx0 : cx1 + 1] |= (dx * dx + dz * dz) <= (radius * radius)


def rasterize_segment_into_mask(
    mask: np.ndarray, x0: float, z0: float, x1: float, z1: float, half_width: float
) -> None:
    """Rasterize a local-coordinate capsule segment into a (64, 64) bool mask."""
    min_x = max(0, int(math.floor(min(x0, x1) - half_width - ORIGIN_X)))
    max_x = min(GRID_DIM - 1, int(math.ceil(max(x0, x1) + half_width - ORIGIN_X)))
    min_z = max(0, int(math.floor(min(z0, z1) - half_width - ORIGIN_Z)))
    max_z = min(GRID_DIM - 1, int(math.ceil(max(z0, z1) + half_width - ORIGIN_Z)))
    if max_x < min_x or max_z < min_z:
        return
    xs = ORIGIN_X + np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
    zs = ORIGIN_Z + np.arange(min_z, max_z + 1, dtype=np.float32) + 0.5
    gx, gz = np.meshgrid(xs, zs)
    vx = x1 - x0
    vz = z1 - z0
    seg_len_sq = vx * vx + vz * vz
    if seg_len_sq <= 1e-6:
        d2 = (gx - x0) ** 2 + (gz - z0) ** 2
    else:
        t = np.clip(((gx - x0) * vx + (gz - z0) * vz) / seg_len_sq, 0.0, 1.0)
        px = x0 + t * vx
        pz = z0 + t * vz
        d2 = (gx - px) ** 2 + (gz - pz) ** 2
    mask[min_z : max_z + 1, min_x : max_x + 1] |= d2 <= (half_width * half_width)


def largest_connected_component(passable: np.ndarray) -> Tuple[np.ndarray, int, float]:
    """Return `(lcc_mask, cell_count, bbox_diameter_u)` for 4-connected passable cells."""
    h, w = passable.shape
    visited = np.zeros((h, w), dtype=bool)
    best_cells: List[Tuple[int, int]] = []

    for iz in range(h):
        row_p = passable[iz]
        row_v = visited[iz]
        for ix in range(w):
            if row_p[ix] and not row_v[ix]:
                comp: List[Tuple[int, int]] = []
                q = deque([(iz, ix)])
                visited[iz, ix] = True
                while q:
                    cz, cx = q.popleft()
                    comp.append((cz, cx))
                    if cz > 0 and passable[cz - 1, cx] and not visited[cz - 1, cx]:
                        visited[cz - 1, cx] = True
                        q.append((cz - 1, cx))
                    if cz + 1 < h and passable[cz + 1, cx] and not visited[cz + 1, cx]:
                        visited[cz + 1, cx] = True
                        q.append((cz + 1, cx))
                    if cx > 0 and passable[cz, cx - 1] and not visited[cz, cx - 1]:
                        visited[cz, cx - 1] = True
                        q.append((cz, cx - 1))
                    if cx + 1 < w and passable[cz, cx + 1] and not visited[cz, cx + 1]:
                        visited[cz, cx + 1] = True
                        q.append((cz, cx + 1))
                if len(comp) > len(best_cells):
                    best_cells = comp

    lcc = np.zeros((h, w), dtype=bool)
    if not best_cells:
        return lcc, 0, 0.0
    zs = np.fromiter((c[0] for c in best_cells), dtype=np.int32)
    xs = np.fromiter((c[1] for c in best_cells), dtype=np.int32)
    lcc[zs, xs] = True
    diam = math.hypot(float(xs.max() - xs.min()), float(zs.max() - zs.min()))
    return lcc, len(best_cells), diam


def compute_cell_clearance(
    passable: np.ndarray,
    obstacles: Sequence[Tuple[float, float, float, int, int]],
) -> np.ndarray:
    """Compute exact Euclidean clearance from cell center to nearest void/border or solid obstacle."""
    # 1. Exact Euclidean distance to nearest impassable cell (or outside 64x64 border)
    # Use multi-source BFS for tight border approximation + exact check against nearby void cells.
    xs = ORIGIN_X + np.arange(GRID_DIM, dtype=np.float32) + 0.5
    zs = ORIGIN_Z + np.arange(GRID_DIM, dtype=np.float32) + 0.5
    gx, gz = np.meshgrid(xs, zs)

    # Distance to arena outer boundary (half-open box [-32, 32])
    clr = np.minimum(
        np.minimum(gx - ORIGIN_X, (ORIGIN_X + ARENA_SIZE_U) - gx),
        np.minimum(gz - ORIGIN_Z, (ORIGIN_Z + ARENA_SIZE_U) - gz),
    ).astype(np.float32)

    # Distance to impassable cells inside the 64x64 grid (only boundary impassable cells matter)
    impassable = ~passable
    if np.any(impassable):
        # Find impassable cells adjacent to at least one passable cell (8-connected)
        p_pad = np.pad(passable, 1, mode="constant", constant_values=False)
        adj_pass = (
            p_pad[:-2, :-2] | p_pad[:-2, 1:-1] | p_pad[:-2, 2:]
            | p_pad[1:-1, :-2] | p_pad[1:-1, 2:]
            | p_pad[2:, :-2] | p_pad[2:, 1:-1] | p_pad[2:, 2:]
        )
        void_edge = impassable & adj_pass
        vz_idx, vx_idx = np.nonzero(void_edge)
        if len(vx_idx) > 0:
            # Distance from cell center (gx, gz) to closest point of impassable square [vx-32, vx-31] x [vz-32, vz-31]
            # Vectorized chunking keeps memory tiny even for complex coastlines.
            vx0 = (ORIGIN_X + vx_idx).astype(np.float32)
            vx1 = vx0 + 1.0
            vz0 = (ORIGIN_Z + vz_idx).astype(np.float32)
            vz1 = vz0 + 1.0
            # Evaluate only on passable cells
            pz_idx, px_idx = np.nonzero(passable)
            px_f = ORIGIN_X + px_idx.astype(np.float32) + 0.5
            pz_f = ORIGIN_Z + pz_idx.astype(np.float32) + 0.5
            min_d = np.full(len(px_idx), 1e9, dtype=np.float32)
            chunk = 128
            for start in range(0, len(vx0), chunk):
                end = min(start + chunk, len(vx0))
                dx = np.maximum(0.0, np.maximum(vx0[None, start:end] - px_f[:, None], px_f[:, None] - vx1[None, start:end]))
                dz = np.maximum(0.0, np.maximum(vz0[None, start:end] - pz_f[:, None], pz_f[:, None] - vz1[None, start:end]))
                d = np.sqrt(dx * dx + dz * dz)
                np.minimum(min_d, d.min(axis=1), out=min_d)
            clr[pz_idx, px_idx] = np.minimum(clr[pz_idx, px_idx], min_d)
        clr[impassable] = 0.0

    # 2. Distance to every solid obstacle surface (`hypot(dx, dz) - radius`)
    for ox, oz, orad, _okind, oflags in obstacles:
        if oflags & OBS_FLAG_NON_SOLID:
            continue
        d = np.sqrt((gx - ox) ** 2 + (gz - oz) ** 2) - float(orad)
        np.minimum(clr, d, out=clr)

    np.maximum(clr, 0.0, out=clr)
    return clr


def select_spawn_points(
    passable: np.ndarray,
    lcc: np.ndarray,
    road_mask: np.ndarray,
    web_mask: np.ndarray,
    obstacles: Sequence[Tuple[float, float, float, int, int]],
    lights: Sequence[Tuple[float, float, float, int, int]],
    preferred_points: Sequence[Tuple[float, float]] = (),
    min_clearance: float = MIN_SPAWN_CLEARANCE,
) -> List[Tuple[float, float, float, int, int]]:
    """Select 4..16 validated open spawn points inside the LCC using farthest-point sampling."""
    clr = compute_cell_clearance(passable, obstacles)
    valid = lcc & (clr >= min_clearance)
    vz, vx = np.nonzero(valid)
    if len(vx) < MIN_SPAWN_POINTS:
        return []

    def _point_flags(lx: float, lz: float, ix: int, iz: int) -> int:
        flags = 0
        if road_mask[iz, ix]:
            flags |= SPAWN_FLAG_ON_ROAD
        if web_mask[iz, ix]:
            flags |= SPAWN_FLAG_ON_WEB
        for fx, fz, fr, _fk, _ff in lights:
            if (lx - fx) ** 2 + (lz - fz) ** 2 <= fr * fr:
                flags |= SPAWN_FLAG_IN_LIGHT
                break
        return flags

    def _point_clearance(lx: float, lz: float) -> Optional[Tuple[float, int, int]]:
        ix = int(math.floor(lx - ORIGIN_X))
        iz = int(math.floor(lz - ORIGIN_Z))
        if not (0 <= ix < GRID_DIM and 0 <= iz < GRID_DIM) or not lcc[iz, ix]:
            return None
        # Exact obstacle clearance + cell border clearance adjusted for sub-cell offset
        c_cell = float(clr[iz, ix]) - math.hypot(lx - (ORIGIN_X + ix + 0.5), lz - (ORIGIN_Z + iz + 0.5))
        c_obs = c_cell
        for ox, oz, orad, _ok, oflags in obstacles:
            if oflags & OBS_FLAG_NON_SOLID:
                continue
            c_obs = min(c_obs, math.hypot(lx - ox, lz - oz) - float(orad))
        c_final = min(c_cell, c_obs)
        if c_final < min_clearance:
            return None
        return c_final, ix, iz

    chosen: List[Tuple[float, float, float, int, int]] = []

    # 1. Include any valid preferred points first (e.g. canonical benchmark combat-trial offsets)
    for px, pz in preferred_points:
        res = _point_clearance(px, pz)
        if res is None:
            continue
        c_val, ix, iz = res
        if any(math.hypot(px - sx, pz - sz) < 2.5 for sx, sz, _, _, _ in chosen):
            continue
        role = SPAWN_ROLE_ANCHOR if not chosen else SPAWN_ROLE_ANY
        chosen.append((float(px), float(pz), float(c_val), role, _point_flags(px, pz, ix, iz)))
        if len(chosen) >= MAX_SPAWN_POINTS:
            return chosen

    cand_x = ORIGIN_X + vx.astype(np.float32) + 0.5
    cand_z = ORIGIN_Z + vz.astype(np.float32) + 0.5
    cand_c = clr[vz, vx].astype(np.float32)

    # 2. Pick anchor near LCC centroid with high clearance (if not already provided)
    if not chosen:
        mean_x = float(cand_x.mean())
        mean_z = float(cand_z.mean())
        # Prefer central, non-web, high-clearance anchor
        dist_center = np.sqrt((cand_x - mean_x) ** 2 + (cand_z - mean_z) ** 2)
        web_pen = np.where(web_mask[vz, vx], 4.0, 0.0).astype(np.float32)
        score = np.minimum(cand_c, 6.0) * 1.5 - dist_center * 0.35 - web_pen
        best_i = int(np.argmax(score))
        ix0, iz0 = int(vx[best_i]), int(vz[best_i])
        sx0, sz0 = float(cand_x[best_i]), float(cand_z[best_i])
        chosen.append((sx0, sz0, float(cand_c[best_i]), SPAWN_ROLE_ANCHOR, _point_flags(sx0, sz0, ix0, iz0)))

    # 3. Greedy farthest-point sampling for remaining spawns (ensuring rich 10..24u fight pairs)
    min_d2 = np.full(len(vx), 1e9, dtype=np.float32)
    for sx, sz, _, _, _ in chosen:
        d2 = (cand_x - sx) ** 2 + (cand_z - sz) ** 2
        np.minimum(min_d2, d2, out=min_d2)

    sep_sq = SPAWN_MIN_SEP * SPAWN_MIN_SEP
    while len(chosen) < MAX_SPAWN_POINTS:
        # Favor points >= SPAWN_MIN_SEP away; fall back to >= 3.5u if needed to hit MIN_SPAWN_POINTS
        thresh = sep_sq if len(chosen) >= MIN_SPAWN_POINTS else (3.5 * 3.5)
        eligible = min_d2 >= thresh
        if not np.any(eligible):
            break
        # Blend farthest distance with modest clearance preference so spawns stay well off walls
        metric = np.where(eligible, np.sqrt(min_d2) + np.minimum(cand_c, 4.0) * 0.6, -1.0)
        best_i = int(np.argmax(metric))
        if metric[best_i] < 0.0:
            break
        ix, iz = int(vx[best_i]), int(vz[best_i])
        sx, sz = float(cand_x[best_i]), float(cand_z[best_i])
        role = SPAWN_ROLE_MOB if (len(chosen) % 2 == 1) else SPAWN_ROLE_ANY
        chosen.append((sx, sz, float(cand_c[best_i]), role, _point_flags(sx, sz, ix, iz)))
        d2 = (cand_x - sx) ** 2 + (cand_z - sz) ** 2
        np.minimum(min_d2, d2, out=min_d2)

    if len(chosen) < MIN_SPAWN_POINTS:
        return []
    return chosen


def finalize_arena(
    *,
    arena_id: int,
    split: int,
    shard: int,
    source: int,
    archetype: int,
    source_world_id: int,
    passable_mask: np.ndarray,
    road_mask: np.ndarray,
    web_mask: np.ndarray,
    obstacles: Sequence[Tuple[float, float, float, int, int]],
    lights: Sequence[Tuple[float, float, float, int, int]],
    webs: Sequence[Tuple[float, float, float, int, int]],
    preferred_spawns: Sequence[Tuple[float, float]] = (),
    benchmark_tag: Optional[str] = None,
) -> Optional[ArenaRecord]:
    """Validate passability, LCC, bitgrid consistency, and open spawns; return ArenaRecord or None."""
    passable = passable_mask.astype(bool, copy=True)
    lcc, lcc_cells, lcc_diam = largest_connected_component(passable)
    if lcc_cells < MIN_LCC_CELLS or lcc_diam < MIN_LCC_DIAMETER:
        return None

    # Enforce strict bounds & cleanliness on all entity lists (check post-f32 rounding)
    max_x = ORIGIN_X + ARENA_SIZE_U
    max_z = ORIGIN_Z + ARENA_SIZE_U

    def _f32_in_box(x: float, z: float) -> Optional[Tuple[float, float]]:
        if not (math.isfinite(x) and math.isfinite(z)):
            return None
        fx = float(np.float32(x))
        fz = float(np.float32(z))
        if ORIGIN_X <= fx < max_x and ORIGIN_Z <= fz < max_z:
            return fx, fz
        return None

    clean_obs: List[Tuple[float, float, float, int, int]] = []
    for ox, oz, orad, okind, oflags in obstacles:
        pos = _f32_in_box(ox, oz)
        if pos is None or not math.isfinite(orad):
            continue
        frad = float(np.float32(orad))
        if frad <= 0.0 or frad > 8.0:
            continue
        clean_obs.append((pos[0], pos[1], frad, int(okind), int(oflags)))

    clean_lights: List[Tuple[float, float, float, int, int]] = []
    for lx, lz, lrad, lkind, lflags in lights:
        pos = _f32_in_box(lx, lz)
        if pos is None or not math.isfinite(lrad):
            continue
        frad = float(np.float32(lrad))
        if frad < 0.5 or frad > 20.0:
            continue
        clean_lights.append((pos[0], pos[1], frad, int(lkind), int(lflags)))

    w_mask = web_mask.astype(bool, copy=True)
    clean_webs: List[Tuple[float, float, float, int, int]] = []
    for wx, wz, wrad, wkind, wflags in webs:
        pos = _f32_in_box(wx, wz)
        if pos is None or not math.isfinite(wrad):
            continue
        frad = float(np.float32(wrad))
        if frad < 1.0 or frad > 16.0:
            continue
        clean_webs.append((pos[0], pos[1], frad, int(wkind), int(wflags)))
        rasterize_circle_into_mask(w_mask, pos[0], pos[1], frad)

    # Mask road and web grids strictly to passable ground
    r_mask = road_mask.astype(bool, copy=True) & passable
    w_mask &= passable

    spawns = select_spawn_points(
        passable=passable,
        lcc=lcc,
        road_mask=r_mask,
        web_mask=w_mask,
        obstacles=clean_obs,
        lights=clean_lights,
        preferred_points=preferred_spawns,
    )
    if not spawns:
        return None

    return ArenaRecord(
        arena_id=arena_id,
        split=split,
        shard=shard,
        source=source,
        archetype=archetype,
        source_world_id=source_world_id,
        passable_grid=bool_grid_to_u64(passable),
        road_grid=bool_grid_to_u64(r_mask),
        web_grid=bool_grid_to_u64(w_mask),
        obstacles=clean_obs,
        lights=clean_lights,
        webs=clean_webs,
        spawns=spawns,
        passable_frac=float(passable.mean()),
        benchmark_tag=benchmark_tag,
    )


# ---------------------------------------------------------------------------
# Binary writer / reader & validator (shared by CLI and unit tests)
# ---------------------------------------------------------------------------
def write_arena_bank(path: Path, split: int, arenas: Sequence[ArenaRecord]) -> Dict[str, Any]:
    """Write a split's arenas into a flat zero-allocation binary file and return stats + SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)

    obs_buf = bytearray()
    light_buf = bytearray()
    web_buf = bytearray()
    spawn_buf = bytearray()
    arena_buf = bytearray()

    obs_total = 0
    light_total = 0
    web_total = 0
    spawn_total = 0

    for a in arenas:
        assert a.split == split, f"Arena {a.arena_id} split {a.split} != file split {split}"
        assert a.passable_grid.shape == (GRID_DIM,)
        assert a.road_grid.shape == (GRID_DIM,)
        assert a.web_grid.shape == (GRID_DIM,)

        obs_off = obs_total
        obs_cnt = len(a.obstacles)
        for ox, oz, orad, okind, oflags in a.obstacles:
            obs_buf.extend(SUBREC_STRUCT.pack(ox, oz, orad, okind, oflags, 0))
        obs_total += obs_cnt

        light_off = light_total
        light_cnt = len(a.lights)
        for lx, lz, lrad, lkind, lflags in a.lights:
            light_buf.extend(SUBREC_STRUCT.pack(lx, lz, lrad, lkind, lflags, 0))
        light_total += light_cnt

        web_off = web_total
        web_cnt = len(a.webs)
        for wx, wz, wrad, wkind, wflags in a.webs:
            web_buf.extend(SUBREC_STRUCT.pack(wx, wz, wrad, wkind, wflags, 0))
        web_total += web_cnt

        spawn_off = spawn_total
        spawn_cnt = len(a.spawns)
        for sx, sz, sclr, srole, sflags in a.spawns:
            spawn_buf.extend(SUBREC_STRUCT.pack(sx, sz, sclr, srole, sflags, 0))
        spawn_total += spawn_cnt

        arena_buf.extend(
            ARENA_HEADER_STRUCT.pack(
                a.arena_id,
                a.split,
                a.shard,
                a.source,
                a.archetype,
                a.size_u,
                a.grid_res,
                a.origin_x,
                a.origin_z,
                a.passable_frac,
                a.source_world_id,
                obs_off,
                obs_cnt,
                light_off,
                light_cnt,
                web_off,
                web_cnt,
                spawn_off,
                spawn_cnt,
            )
        )
        arena_buf.extend(GRID_ROWS_STRUCT.pack(*(int(v) for v in a.passable_grid)))
        arena_buf.extend(GRID_ROWS_STRUCT.pack(*(int(v) for v in a.road_grid)))
        arena_buf.extend(GRID_ROWS_STRUCT.pack(*(int(v) for v in a.web_grid)))

    header = HEADER_STRUCT.pack(
        MAGIC,
        FORMAT_VERSION,
        split,
        len(arenas),
        obs_total,
        light_total,
        web_total,
        spawn_total,
        ARENA_STRIDE,
        SUBREC_STRIDE,
        SUBREC_STRIDE,
        SUBREC_STRIDE,
        SUBREC_STRIDE,
        b"\x00" * 8,
    )

    tmp = path.with_suffix(path.suffix + ".tmp")
    hasher = hashlib.sha256()
    with tmp.open("wb") as fh:
        for chunk in (header, arena_buf, obs_buf, light_buf, web_buf, spawn_buf):
            fh.write(chunk)
            hasher.update(chunk)
    tmp.replace(path)

    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": hasher.hexdigest(),
        "num_arenas": len(arenas),
        "num_obstacles": obs_total,
        "num_lights": light_total,
        "num_webs": web_total,
        "num_spawns": spawn_total,
    }


def read_arena_bank(path: Path) -> Tuple[Dict[str, int], List[ArenaRecord]]:
    """Read and unpack a `DSTCA001` binary arena bank file back into ArenaRecord instances."""
    data = path.read_bytes()
    if len(data) < HEADER_SIZE:
        raise ValueError(f"Arena bank {path} is too small ({len(data)} bytes).")

    (
        magic,
        version,
        split,
        num_arenas,
        num_obs,
        num_lights,
        num_webs,
        num_spawns,
        arena_stride,
        obs_stride,
        light_stride,
        web_stride,
        spawn_stride,
        _reserved,
    ) = HEADER_STRUCT.unpack_from(data, 0)

    if magic != MAGIC:
        raise ValueError(f"Bad magic {magic!r} in {path}, expected {MAGIC!r}.")
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported format version {version} in {path}.")
    if (arena_stride, obs_stride, light_stride, web_stride, spawn_stride) != (
        ARENA_STRIDE,
        SUBREC_STRIDE,
        SUBREC_STRIDE,
        SUBREC_STRIDE,
        SUBREC_STRIDE,
    ):
        raise ValueError(f"Unexpected record strides in {path}.")

    off_arenas = HEADER_SIZE
    off_obs = off_arenas + num_arenas * ARENA_STRIDE
    off_lights = off_obs + num_obs * SUBREC_STRIDE
    off_webs = off_lights + num_lights * SUBREC_STRIDE
    off_spawns = off_webs + num_webs * SUBREC_STRIDE
    expected_len = off_spawns + num_spawns * SUBREC_STRIDE
    if len(data) != expected_len:
        raise ValueError(f"Size mismatch in {path}: got {len(data)}, expected {expected_len}.")

    def _read_subrecs(base: int, count: int) -> List[Tuple[float, float, float, int, int]]:
        out: List[Tuple[float, float, float, int, int]] = []
        for i in range(count):
            v0, v1, v2, k, f, _pad = SUBREC_STRUCT.unpack_from(data, base + i * SUBREC_STRIDE)
            out.append((v0, v1, v2, k, f))
        return out

    all_obs = _read_subrecs(off_obs, num_obs)
    all_lights = _read_subrecs(off_lights, num_lights)
    all_webs = _read_subrecs(off_webs, num_webs)
    all_spawns = _read_subrecs(off_spawns, num_spawns)

    arenas: List[ArenaRecord] = []
    for i in range(num_arenas):
        pos = off_arenas + i * ARENA_STRIDE
        (
            arena_id,
            rec_split,
            shard,
            source,
            archetype,
            size_u,
            grid_res,
            origin_x,
            origin_z,
            passable_frac,
            source_world_id,
            obs_off,
            obs_cnt,
            light_off,
            light_cnt,
            web_off,
            web_cnt,
            spawn_off,
            spawn_cnt,
        ) = ARENA_HEADER_STRUCT.unpack_from(data, pos)
        if obs_off + obs_cnt > num_obs:
            raise ValueError(f"Arena {arena_id} obstacle slice out of bounds.")
        if light_off + light_cnt > num_lights:
            raise ValueError(f"Arena {arena_id} light slice out of bounds.")
        if web_off + web_cnt > num_webs:
            raise ValueError(f"Arena {arena_id} web slice out of bounds.")
        if spawn_off + spawn_cnt > num_spawns:
            raise ValueError(f"Arena {arena_id} spawn slice out of bounds.")
        g_off = pos + ARENA_HEADER_STRUCT.size
        p_grid = np.array(GRID_ROWS_STRUCT.unpack_from(data, g_off), dtype=np.uint64)
        r_grid = np.array(GRID_ROWS_STRUCT.unpack_from(data, g_off + 512), dtype=np.uint64)
        w_grid = np.array(GRID_ROWS_STRUCT.unpack_from(data, g_off + 1024), dtype=np.uint64)
        arenas.append(
            ArenaRecord(
                arena_id=arena_id,
                split=rec_split,
                shard=shard,
                source=source,
                archetype=archetype,
                source_world_id=source_world_id,
                passable_grid=p_grid,
                road_grid=r_grid,
                web_grid=w_grid,
                obstacles=all_obs[obs_off : obs_off + obs_cnt],
                lights=all_lights[light_off : light_off + light_cnt],
                webs=all_webs[web_off : web_off + web_cnt],
                spawns=all_spawns[spawn_off : spawn_off + spawn_cnt],
                passable_frac=passable_frac,
                size_u=size_u,
                grid_res=grid_res,
                origin_x=origin_x,
                origin_z=origin_z,
            )
        )

    meta = {
        "version": version,
        "split": split,
        "num_arenas": num_arenas,
        "num_obstacles": num_obs,
        "num_lights": num_lights,
        "num_webs": num_webs,
        "num_spawns": num_spawns,
    }
    return meta, arenas


def validate_arena_record(a: ArenaRecord) -> List[str]:
    """Return a list of invariant violations for `a` (empty list means completely valid)."""
    errs: List[str] = []
    if not (0 <= a.split < len(SPLIT_NAMES)):
        errs.append(f"invalid split {a.split}")
    if not (0 <= a.shard < len(SHARD_NAMES)):
        errs.append(f"invalid shard {a.shard}")
    if not (0 <= a.source < len(SOURCE_NAMES)):
        errs.append(f"invalid source {a.source}")
    if not (0 <= a.archetype < len(ARCHETYPE_NAMES)):
        errs.append(f"invalid archetype {a.archetype}")
    if a.size_u != ARENA_SIZE_U or a.grid_res != GRID_RES_U:
        errs.append(f"bad grid dimensions size={a.size_u} res={a.grid_res}")
    if not math.isfinite(a.passable_frac) or not (0.0 < a.passable_frac <= 1.0):
        errs.append(f"bad passable_frac={a.passable_frac}")

    passable = u64_to_bool_grid(a.passable_grid)
    roads = u64_to_bool_grid(a.road_grid)
    webs_g = u64_to_bool_grid(a.web_grid)

    if abs(float(passable.mean()) - a.passable_frac) > 1e-4:
        errs.append("passable_frac disagrees with passable_grid")
    if np.any(roads & ~passable):
        errs.append("road_grid has bits on impassable cells")
    if np.any(webs_g & ~passable):
        errs.append("web_grid has bits on impassable cells")

    lcc, lcc_cells, lcc_diam = largest_connected_component(passable)
    if lcc_cells < MIN_LCC_CELLS:
        errs.append(f"LCC too small: {lcc_cells} < {MIN_LCC_CELLS}")
    if lcc_diam < MIN_LCC_DIAMETER:
        errs.append(f"LCC diameter too small: {lcc_diam:.2f} < {MIN_LCC_DIAMETER}")

    for idx, (ox, oz, orad, okind, _oflags) in enumerate(a.obstacles):
        if not (math.isfinite(ox) and math.isfinite(oz) and math.isfinite(orad)):
            errs.append(f"obstacle {idx} non-finite")
        elif not (ORIGIN_X <= ox < ORIGIN_X + ARENA_SIZE_U and ORIGIN_Z <= oz < ORIGIN_Z + ARENA_SIZE_U):
            errs.append(f"obstacle {idx} out of bounds ({ox}, {oz})")
        elif not (0.05 <= orad <= 8.0):
            errs.append(f"obstacle {idx} bad radius {orad}")
        if not (0 <= okind < len(OBSTACLE_KIND_NAMES)):
            errs.append(f"obstacle {idx} bad kind {okind}")

    for idx, (lx, lz, lrad, lkind, _lflags) in enumerate(a.lights):
        if not (math.isfinite(lx) and math.isfinite(lz) and math.isfinite(lrad)):
            errs.append(f"light {idx} non-finite")
        elif not (ORIGIN_X <= lx < ORIGIN_X + ARENA_SIZE_U and ORIGIN_Z <= lz < ORIGIN_Z + ARENA_SIZE_U):
            errs.append(f"light {idx} out of bounds")
        elif not (0.5 <= lrad <= 20.0):
            errs.append(f"light {idx} bad radius {lrad}")
        if not (0 <= lkind < len(LIGHT_KIND_NAMES)):
            errs.append(f"light {idx} bad kind {lkind}")

    for idx, (wx, wz, wrad, wkind, _wflags) in enumerate(a.webs):
        if not (math.isfinite(wx) and math.isfinite(wz) and math.isfinite(wrad)):
            errs.append(f"web {idx} non-finite")
        elif not (ORIGIN_X <= wx < ORIGIN_X + ARENA_SIZE_U and ORIGIN_Z <= wz < ORIGIN_Z + ARENA_SIZE_U):
            errs.append(f"web {idx} out of bounds")
        elif not (1.0 <= wrad <= 16.0):
            errs.append(f"web {idx} bad radius {wrad}")
        if not (0 <= wkind < len(WEB_KIND_NAMES)):
            errs.append(f"web {idx} bad kind {wkind}")

    if len(a.spawns) < MIN_SPAWN_POINTS:
        errs.append(f"too few spawns: {len(a.spawns)}")
    for idx, (sx, sz, sclr, srole, _sflags) in enumerate(a.spawns):
        if not (math.isfinite(sx) and math.isfinite(sz) and math.isfinite(sclr)):
            errs.append(f"spawn {idx} non-finite")
            continue
        ix = int(math.floor(sx - ORIGIN_X))
        iz = int(math.floor(sz - ORIGIN_Z))
        if not (0 <= ix < GRID_DIM and 0 <= iz < GRID_DIM) or not lcc[iz, ix]:
            errs.append(f"spawn {idx} ({sx:.2f}, {sz:.2f}) not in passable LCC")
        if sclr < MIN_SPAWN_CLEARANCE - 1e-3:
            errs.append(f"spawn {idx} clearance {sclr:.2f} < {MIN_SPAWN_CLEARANCE}")
        if not (0 <= srole < len(SPAWN_ROLE_NAMES)):
            errs.append(f"spawn {idx} bad role {srole}")
        for ox, oz, orad, _ok, oflags in a.obstacles:
            if oflags & OBS_FLAG_NON_SOLID:
                continue
            d = math.hypot(sx - ox, sz - oz)
            if d < orad + WILSON_PHYS_RADIUS - 1e-3:
                errs.append(f"spawn {idx} overlaps obstacle at dist {d:.2f} < {orad + WILSON_PHYS_RADIUS:.2f}")
                break

    return errs


# ---------------------------------------------------------------------------
# Source A: Real 10,000-map `map_dataset` tile cutout extractor
# ---------------------------------------------------------------------------
def _tiles_passable_mask(tiles: np.ndarray) -> np.ndarray:
    clipped = np.clip(tiles, 0, len(_TILE_PASSABLE_LUT) - 1)
    return _TILE_PASSABLE_LUT[clipped].astype(bool)


def _expand_tile_patch_to_1u(patch_16: np.ndarray) -> np.ndarray:
    """Expand a (16, 16) tile-level bool/uint8 grid into (64, 64) 1.0u grid."""
    return np.repeat(np.repeat(patch_16.astype(bool), 4, axis=0), 4, axis=1)


def _collect_web_turf_records(tiles_16: np.ndarray) -> List[Tuple[float, float, float, int, int]]:
    """Create WebRec entries for WORLD_TILES.WEB (tile ID 9) tiles in a 16x16 patch."""
    webs: List[Tuple[float, float, float, int, int]] = []
    wz_idx, wx_idx = np.nonzero(tiles_16 == WORLD_TILE_WEB)
    for dt_y, dt_x in zip(wz_idx.tolist(), wx_idx.tolist()):
        lx = ORIGIN_X + dt_x * 4.0 + 2.0
        lz = ORIGIN_Z + dt_y * 4.0 + 2.0
        webs.append((lx, lz, 2.5, WEB_TURF, 0))
    return webs


def _pick_patch_origin_for_archetype(
    shard: str,
    archetype_name: str,
    tiles: np.ndarray,
    roads: np.ndarray,
    biomes: np.ndarray,
    biome_idx: Dict[str, int],
    poi_coords: np.ndarray,
    poi_name_to_idx: Dict[str, int],
    rng: random.Random,
    used_centers: Sequence[Tuple[int, int]],
) -> Optional[Tuple[int, int]]:
    """Choose a (tx0, ty0) 16x16 tile patch origin matching `archetype_name`."""
    h, w = tiles.shape
    max_x0 = w - PATCH_TILES
    max_y0 = h - PATCH_TILES
    if max_x0 <= 0 or max_y0 <= 0:
        return None
    passable_t = _tiles_passable_mask(tiles)

    def _far_enough(tx0: int, ty0: int) -> bool:
        cx, cy = tx0 + 8, ty0 + 8
        return all((cx - ux) ** 2 + (cy - uy) ** 2 >= 12 * 12 for ux, uy in used_centers)

    def _window_from_center(cx: int, cy: int) -> Tuple[int, int]:
        tx0 = max(0, min(max_x0, cx - 8 + rng.randint(-2, 2)))
        ty0 = max(0, min(max_y0, cy - 8 + rng.randint(-2, 2)))
        return tx0, ty0

    # Build candidate anchor tiles depending on archetype
    cand_coords: List[Tuple[int, int]] = []

    def _add_poi_anchors(names: Sequence[str]) -> None:
        if len(poi_coords) == 0:
            return
        idxs = {poi_name_to_idx[n] for n in names if n in poi_name_to_idx}
        if not idxs:
            return
        mask = np.isin(poi_coords[:, 0], list(idxs))
        rows = poi_coords[mask]
        for row in rows:
            cand_coords.append((int(row[2]), int(row[1])))

    def _add_biome_anchors(names: Sequence[str], max_sample: int = 80) -> None:
        mask = np.zeros((h, w), dtype=bool)
        for n in names:
            if n in biome_idx:
                mask |= biomes[biome_idx[n]] != 0
        mask &= passable_t
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return
        step = max(1, len(xs) // max_sample)
        for i in range(0, len(xs), step):
            cand_coords.append((int(xs[i]), int(ys[i])))

    if shard == "surface":
        if archetype_name == "surface_coast":
            coastal = np.isin(tiles, list(OCEAN_COASTAL_TILES))
            p_pad = np.pad(passable_t, 1, mode="constant", constant_values=False)
            near_land = (
                p_pad[:-2, 1:-1] | p_pad[2:, 1:-1] | p_pad[1:-1, :-2] | p_pad[1:-1, 2:]
            )
            ys, xs = np.nonzero(coastal & near_land)
            step = max(1, len(xs) // 80)
            for i in range(0, len(xs), step):
                cand_coords.append((int(xs[i]), int(ys[i])))
        elif archetype_name == "surface_road":
            ys, xs = np.nonzero((roads != 0) & passable_t)
            step = max(1, len(xs) // 80)
            for i in range(0, len(xs), step):
                cand_coords.append((int(xs[i]), int(ys[i])))
        elif archetype_name == "surface_forest":
            _add_biome_anchors(("biome_forest", "biome_deciduous_other"))
        elif archetype_name == "surface_rocky":
            _add_poi_anchors(("poi_tallbirdnest", "poi_gold_rock"))
            _add_biome_anchors(("biome_rocky_gold", "biome_spider_quarry"), 40)
        elif archetype_name == "surface_savanna":
            _add_poi_anchors(("poi_beefalo",))
            _add_biome_anchors(("biome_savanna",), 50)
        elif archetype_name == "surface_swamp":
            _add_biome_anchors(("biome_swamp",))
        elif archetype_name == "surface_pig_village":
            _add_poi_anchors(("poi_pighouse", "poi_pigking", "poi_pigtorch"))
            _add_biome_anchors(("biome_pig_village", "biome_pig_king"), 30)
        elif archetype_name == "surface_spider_nest":
            _add_poi_anchors(("poi_spiderden",))
        elif archetype_name == "surface_open_field":
            _add_biome_anchors(("biome_spawn_grassland", "biome_mosaic_meadow", "biome_savanna"))
    else:
        if archetype_name == "caves_mud":
            _add_biome_anchors(("biome_mud",))
            _add_poi_anchors(("poi_lightbulb",))
        elif archetype_name == "caves_fungal":
            _add_biome_anchors(("biome_blue_mushtree", "biome_green_mushtree", "biome_red_mushtree"))
        elif archetype_name == "caves_stalagmite":
            _add_biome_anchors(("biome_rocky_spillagmite", "biome_bat_cave"))
        elif archetype_name == "caves_ruins_room":
            _add_poi_anchors(("poi_ancient_altar", "poi_ruins_clockworks", "poi_nightmarelight", "poi_monkeybarrel"))
            _add_biome_anchors(("biome_ruins_military", "biome_ruins_sacred", "biome_ruins_village", "biome_ruins_wilds"), 50)
        elif archetype_name == "caves_labyrinth_bridge":
            _add_poi_anchors(("poi_dropperweb",))
            _add_biome_anchors(("biome_labyrinth",), 60)
        elif archetype_name == "caves_bunny_village":
            _add_poi_anchors(("poi_rabbithouse", "poi_spiderhole", "poi_slurtlehole"))
            _add_biome_anchors(("biome_cave_swamp_bunny",), 40)

    if not cand_coords:
        return None
    rng.shuffle(cand_coords)

    for cx, cy in cand_coords[:48]:
        tx0, ty0 = _window_from_center(cx, cy)
        if not _far_enough(tx0, ty0):
            continue
        p_win = passable_t[ty0 : ty0 + PATCH_TILES, tx0 : tx0 + PATCH_TILES]
        land_frac = float(p_win.mean())
        if archetype_name == "surface_coast":
            if not (0.25 <= land_frac <= 0.80):
                continue
        elif archetype_name == "caves_labyrinth_bridge":
            if not (0.14 <= land_frac <= 0.72):
                continue
        elif archetype_name == "surface_road":
            r_win = roads[ty0 : ty0 + PATCH_TILES, tx0 : tx0 + PATCH_TILES]
            if int(r_win.sum()) < 6 or land_frac < 0.45:
                continue
        elif land_frac < 0.20:
            continue
        return tx0, ty0
    return None


def extract_from_map_dataset(
    dataset_dir: Path,
    split_name: str,
    shard: str,
    target_count: int,
    next_id: int,
    seed: int,
) -> Tuple[List[ArenaRecord], List[int], int]:
    """Sample `target_count` 64x64u real tile cutouts strictly from `splits.json[shard][split_name]`."""
    splits_path = dataset_dir / "splits.json"
    splits_doc = json.loads(splits_path.read_text(encoding="utf-8"))
    if splits_doc.get("taxonomy_hash") != TAXONOMY_HASH:
        raise ValueError(
            f"map_dataset taxonomy_hash mismatch: {splits_doc.get('taxonomy_hash')} != {TAXONOMY_HASH}"
        )

    split_files: List[str] = list(splits_doc[shard][split_name])
    if not split_files:
        return [], [], next_id

    rng = random.Random(f"map_dataset:{seed}:{shard}:{split_name}")
    rng.shuffle(split_files)

    spec = get_shard_spec(shard)
    biome_idx = {name: idx for idx, name in enumerate(spec.biomes)}
    poi_name_to_idx = {name: idx for idx, name in enumerate(spec.pois)}
    poi_idx_to_name = list(spec.pois)

    if shard == "surface":
        archetypes = (
            "surface_coast",
            "surface_road",
            "surface_forest",
            "surface_rocky",
            "surface_savanna",
            "surface_swamp",
            "surface_pig_village",
            "surface_spider_nest",
        )
    else:
        archetypes = (
            "caves_mud",
            "caves_fungal",
            "caves_stalagmite",
            "caves_ruins_room",
            "caves_labyrinth_bridge",
            "caves_bunny_village",
        )

    per_arch_quota = max(1, target_count // len(archetypes))
    arch_counts: Counter[str] = Counter()
    arenas: List[ArenaRecord] = []
    used_world_ids: set[int] = set()
    split_id = SPLIT_TO_ID[split_name]
    shard_id = SHARD_TO_ID[shard]
    source_id = SOURCE_TO_ID["map_dataset_10k"]

    # Iterate over split maps (cycling cleanly if split has fewer maps than target_count)
    file_cursor = 0
    passes = 0
    max_passes = max(4, (target_count // max(1, len(split_files))) + 3)

    while len(arenas) < target_count and passes < max_passes:
        fname = split_files[file_cursor]
        file_cursor += 1
        if file_cursor >= len(split_files):
            file_cursor = 0
            passes += 1
            rng.shuffle(split_files)

        npz_path = dataset_dir / shard / fname
        if not npz_path.is_file():
            continue
        world_id = int(npz_path.stem.split("_")[-1])
        parsed = load_parsed_map(npz_path, expected_shard=shard)

        # Pick 1..2 needed archetypes from this map
        needed_archs = [a for a in archetypes if arch_counts[a] < per_arch_quota]
        if not needed_archs:
            needed_archs = list(archetypes)
        rng.shuffle(needed_archs)

        used_centers: List[Tuple[int, int]] = []
        extracted_here = 0
        max_per_map = 2 if len(split_files) < target_count else 1

        for arch_name in needed_archs:
            if extracted_here >= max_per_map or len(arenas) >= target_count:
                break
            origin = _pick_patch_origin_for_archetype(
                shard=shard,
                archetype_name=arch_name,
                tiles=parsed.tiles,
                roads=parsed.roads,
                biomes=parsed.biomes,
                biome_idx=biome_idx,
                poi_coords=parsed.poi_coords,
                poi_name_to_idx=poi_name_to_idx,
                rng=rng,
                used_centers=used_centers,
            )
            if origin is None:
                continue
            tx0, ty0 = origin
            tiles_16 = parsed.tiles[ty0 : ty0 + PATCH_TILES, tx0 : tx0 + PATCH_TILES]
            roads_16 = parsed.roads[ty0 : ty0 + PATCH_TILES, tx0 : tx0 + PATCH_TILES]
            passable_16 = _tiles_passable_mask(tiles_16)
            passable_64 = _expand_tile_patch_to_1u(passable_16)
            road_64 = _expand_tile_patch_to_1u((roads_16 != 0) | (tiles_16 == WORLD_TILE_ROAD))
            web_64 = _expand_tile_patch_to_1u(tiles_16 == WORLD_TILE_WEB)

            obstacles: List[Tuple[float, float, float, int, int]] = []
            lights: List[Tuple[float, float, float, int, int]] = []
            webs: List[Tuple[float, float, float, int, int]] = _collect_web_turf_records(tiles_16)

            # Project real POIs within the 16x16 tile patch into local coordinates
            if len(parsed.poi_coords) > 0:
                in_box = (
                    (parsed.poi_coords[:, 2] >= tx0)
                    & (parsed.poi_coords[:, 2] < tx0 + PATCH_TILES)
                    & (parsed.poi_coords[:, 1] >= ty0)
                    & (parsed.poi_coords[:, 1] < ty0 + PATCH_TILES)
                )
                sub_pois = parsed.poi_coords[in_box]
                placed_xy: List[Tuple[float, float, float]] = []
                for p_idx, py, px in sub_pois:
                    poi_name = poi_idx_to_name[int(p_idx)]
                    prefab = POI_CHANNEL_TO_PREFAB.get(poi_name)
                    if not prefab:
                        continue
                    dt_x = int(px) - tx0
                    dt_y = int(py) - ty0
                    if not passable_16[dt_y, dt_x]:
                        continue
                    # Deterministic sub-tile placement inside tile (dt_x, dt_y)
                    obs_spec = PREFAB_OBSTACLES.get(prefab)
                    rad_check = obs_spec[0] if obs_spec else 0.5
                    lx, lz = ORIGIN_X + dt_x * 4.0 + 2.0, ORIGIN_Z + dt_y * 4.0 + 2.0
                    for _ in range(4):
                        jx = rng.uniform(-1.35, 1.35)
                        jz = rng.uniform(-1.35, 1.35)
                        cx_l = ORIGIN_X + dt_x * 4.0 + 2.0 + jx
                        cz_l = ORIGIN_Z + dt_y * 4.0 + 2.0 + jz
                        if all(math.hypot(cx_l - ox, cz_l - oz) >= (rad_check + orad + 0.1) for ox, oz, orad in placed_xy):
                            lx, lz = cx_l, cz_l
                            break
                    if obs_spec is not None:
                        obstacles.append((lx, lz, obs_spec[0], obs_spec[1], obs_spec[2]))
                        placed_xy.append((lx, lz, obs_spec[0]))
                    light_spec = PREFAB_LIGHTS.get(prefab)
                    if light_spec is not None:
                        if prefab == "flower_cave" and rng.random() < 0.30:
                            lights.append((lx, lz, 12.54, LIGHT_FLOWER_MULTI, LIGHT_FLAG_FLOWER_CYCLE))
                        else:
                            lights.append((lx, lz, light_spec[0], light_spec[1], light_spec[2]))
                    web_spec = PREFAB_WEBS.get(prefab)
                    if web_spec is not None:
                        webs.append((lx, lz, web_spec[0], web_spec[1], web_spec[2]))

            rec = finalize_arena(
                arena_id=next_id,
                split=split_id,
                shard=shard_id,
                source=source_id,
                archetype=ARCHETYPE_TO_ID[arch_name],
                source_world_id=world_id,
                passable_mask=passable_64,
                road_mask=road_64,
                web_mask=web_64,
                obstacles=obstacles,
                lights=lights,
                webs=webs,
            )
            if rec is None:
                continue
            arenas.append(rec)
            used_world_ids.add(world_id)
            used_centers.append((tx0 + 8, ty0 + 8))
            arch_counts[arch_name] += 1
            next_id += 1
            extracted_here += 1

    return arenas, sorted(used_world_ids), next_id


# ---------------------------------------------------------------------------
# Source B: Real sub-tile entity patches from offline DST worldgen saves
# ---------------------------------------------------------------------------
def _parse_world_road_polylines(map_body: str) -> List[List[Tuple[float, float]]]:
    """Extract continuous world-space `(wx, wz)` polylines from `map.roads`."""
    polylines: List[List[Tuple[float, float]]] = []
    m = re.search(r"\broads=\{", map_body)
    if not m:
        return polylines
    roads_content, _ = _extract_balanced_braces(map_body, m.end() - 1)
    idx = 0
    n = len(roads_content)
    while idx < n:
        brace = roads_content.find("{", idx)
        if brace == -1:
            break
        entry, end_idx = _extract_balanced_braces(roads_content, brace)
        idx = end_idx + 1
        pts = [(float(pm.group(1)), float(pm.group(2))) for pm in _RE_NUM_PAIR.finditer(entry)]
        if len(pts) >= 2:
            polylines.append(pts)
    return polylines


@dataclass
class RawWorldEntities:
    shard: str
    width: int
    height: int
    tiles: np.ndarray              # uint16[H, W]
    roads_tile: np.ndarray         # uint8[H, W]
    road_polylines: List[List[Tuple[float, float]]]
    biomes: np.ndarray             # uint8[B, H, W]
    # Exact world-space entity lists: (wx, wz, radius, kind, flags)
    obstacles: List[Tuple[float, float, float, int, int]]
    lights: List[Tuple[float, float, float, int, int]]
    webs: List[Tuple[float, float, float, int, int]]
    poi_coords: np.ndarray         # int16[N, 3] for biome/POI patch anchoring


def parse_worldgen_save_entities(save_path: Path, expected_shard: str) -> RawWorldEntities:
    """Parse a raw DST `0000000002` Lua save file for tiles, biomes, road splines, and exact sub-tile entities."""
    text = save_path.read_text(encoding="utf-8", errors="replace")
    m_map = _RE_MAP_FN.search(text)
    if not m_map:
        raise ValueError(f"Missing map_fn in save file {save_path}")
    map_body = m_map.group(1)

    m_prefab = _RE_PREFAB.search(map_body)
    if not m_prefab:
        raise ValueError(f"Missing world prefab in save file {save_path}")
    detected = "caves" if m_prefab.group(1) == "cave" else "surface"
    if detected != expected_shard:
        raise ValueError(f"Save {save_path} shard {detected} != expected {expected_shard}")

    spec = get_shard_spec(expected_shard)
    width, height, tiles = _parse_tiles(map_body)
    biomes = _parse_topology_biomes(map_body, tiles, spec)
    road_polylines = _parse_world_road_polylines(map_body)

    # Tile-level road mask for fast road patch discovery
    roads_tile = (tiles == WORLD_TILE_ROAD).astype(np.uint8)
    for pts in road_polylines:
        for (ax, az), (bx, bz) in zip(pts, pts[1:]):
            steps = max(1, int(math.hypot(bx - ax, bz - az) / 2.0))
            for s in range(steps + 1):
                t = s / steps
                wx = ax + (bx - ax) * t
                wz = az + (bz - az) * t
                tx = int(math.floor(wx / TILE_SIZE_WORLD + 0.5 + width / 2.0))
                ty = int(math.floor(wz / TILE_SIZE_WORLD + 0.5 + height / 2.0))
                if 0 <= tx < width and 0 <= ty < height:
                    roads_tile[ty, tx] = 1

    obstacles: List[Tuple[float, float, float, int, int]] = []
    lights: List[Tuple[float, float, float, int, int]] = []
    webs: List[Tuple[float, float, float, int, int]] = []
    poi_rows: List[Tuple[int, int, int]] = []

    relevant = set(PREFAB_OBSTACLES) | set(PREFAB_LIGHTS) | set(PREFAB_WEBS) | set(spec.prefab_to_poi_idx)

    for m in _RE_ENT_BLOCK.finditer(text):
        prefab = m.group(1)
        if prefab not in relevant:
            continue
        obs_spec = PREFAB_OBSTACLES.get(prefab)
        light_spec = PREFAB_LIGHTS.get(prefab)
        web_spec = PREFAB_WEBS.get(prefab)
        poi_idx = spec.prefab_to_poi_idx.get(prefab)

        body, _ = _extract_balanced_braces(text, m.end() - 1)
        idx = 0
        n = len(body)
        while idx < n:
            brace = body.find("{", idx)
            if brace == -1:
                break
            rec, end_idx = _extract_balanced_braces(body, brace)
            idx = end_idx + 1
            top = _strip_nested_braces(rec)
            wx: Optional[float] = None
            wz: Optional[float] = None
            for fm in _RE_TOP_FIELD.finditer(top):
                if fm.group(1) == "x":
                    wx = float(fm.group(2))
                elif fm.group(1) == "z":
                    wz = float(fm.group(2))
            if wx is None or wz is None or not (math.isfinite(wx) and math.isfinite(wz)):
                continue

            if obs_spec is not None:
                rad, kind, flags = obs_spec
                # Refine rock_petrified_tree radius from serialized treeSize when present
                if prefab == "rock_petrified_tree":
                    mts = _RE_TREESIZE.search(rec)
                    if mts:
                        ts = int(mts.group(1))
                        rad = 1.00 if ts == 3 else (0.25 if ts in (1, 4) else 0.65)
                obstacles.append((wx, wz, rad, kind, flags))

            if light_spec is not None:
                lights.append((wx, wz, light_spec[0], light_spec[1], light_spec[2]))

            if web_spec is not None:
                wrad, wkind, wflags = web_spec
                if prefab == "spiderden":
                    mst = _RE_STAGE.search(rec)
                    if mst and int(mst.group(1)) >= 2:
                        wrad = 9.00
                webs.append((wx, wz, wrad, wkind, wflags))

            if poi_idx is not None:
                tx = int(math.floor(wx / TILE_SIZE_WORLD + 0.5 + width / 2.0))
                ty = int(math.floor(wz / TILE_SIZE_WORLD + 0.5 + height / 2.0))
                if 0 <= tx < width and 0 <= ty < height:
                    poi_rows.append((poi_idx, ty, tx))

    poi_arr = np.asarray(poi_rows, dtype=np.int16) if poi_rows else np.zeros((0, 3), dtype=np.int16)
    return RawWorldEntities(
        shard=expected_shard,
        width=width,
        height=height,
        tiles=tiles,
        roads_tile=roads_tile,
        road_polylines=road_polylines,
        biomes=biomes,
        obstacles=obstacles,
        lights=lights,
        webs=webs,
        poi_coords=poi_arr,
    )


def extract_patches_from_raw_world(
    raw: RawWorldEntities,
    *,
    split_id: int,
    world_id: int,
    patches_target: int,
    seed: int,
) -> List[ArenaRecord]:
    """Extract `patches_target` non-overlapping exact sub-tile 64x64u patches from `raw`."""
    spec = get_shard_spec(raw.shard)
    biome_idx = {name: idx for idx, name in enumerate(spec.biomes)}
    poi_name_to_idx = {name: idx for idx, name in enumerate(spec.pois)}
    shard_id = SHARD_TO_ID[raw.shard]
    source_id = SOURCE_TO_ID["worldgen_save"]

    if raw.shard == "surface":
        archetypes = (
            "surface_coast",
            "surface_road",
            "surface_forest",
            "surface_rocky",
            "surface_savanna",
            "surface_swamp",
            "surface_pig_village",
            "surface_spider_nest",
        )
    else:
        archetypes = (
            "caves_mud",
            "caves_fungal",
            "caves_stalagmite",
            "caves_ruins_room",
            "caves_labyrinth_bridge",
            "caves_bunny_village",
        )

    # Pre-index world entities into float64 arrays for exact window queries
    obs_xy = np.array([(e[0], e[1]) for e in raw.obstacles], dtype=np.float64) if raw.obstacles else np.zeros((0, 2), dtype=np.float64)
    light_xy = np.array([(e[0], e[1]) for e in raw.lights], dtype=np.float64) if raw.lights else np.zeros((0, 2), dtype=np.float64)
    web_xy = np.array([(e[0], e[1]) for e in raw.webs], dtype=np.float64) if raw.webs else np.zeros((0, 2), dtype=np.float64)

    rng = random.Random(f"raw_world:{seed}:{raw.shard}:{world_id}")
    used_centers: List[Tuple[int, int]] = []
    out: List[ArenaRecord] = []

    # Cycle archetypes evenly so every world contributes diverse biomes
    arch_schedule: List[str] = []
    while len(arch_schedule) < patches_target * 2:
        batch = list(archetypes)
        rng.shuffle(batch)
        arch_schedule.extend(batch)

    for arch_name in arch_schedule:
        if len(out) >= patches_target:
            break
        origin = _pick_patch_origin_for_archetype(
            shard=raw.shard,
            archetype_name=arch_name,
            tiles=raw.tiles,
            roads=raw.roads_tile,
            biomes=raw.biomes,
            biome_idx=biome_idx,
            poi_coords=raw.poi_coords,
            poi_name_to_idx=poi_name_to_idx,
            rng=rng,
            used_centers=used_centers,
        )
        if origin is None:
            continue
        tx0, ty0 = origin
        x_min = (tx0 - raw.width / 2.0 - 0.5) * TILE_SIZE_WORLD
        z_min = (ty0 - raw.height / 2.0 - 0.5) * TILE_SIZE_WORLD
        x_max = x_min + ARENA_SIZE_U
        z_max = z_min + ARENA_SIZE_U
        cx_w = x_min + 32.0
        cz_w = z_min + 32.0

        tiles_16 = raw.tiles[ty0 : ty0 + PATCH_TILES, tx0 : tx0 + PATCH_TILES]
        passable_16 = _tiles_passable_mask(tiles_16)
        passable_64 = _expand_tile_patch_to_1u(passable_16)
        road_64 = _expand_tile_patch_to_1u(tiles_16 == WORLD_TILE_ROAD)
        web_64 = _expand_tile_patch_to_1u(tiles_16 == WORLD_TILE_WEB)

        # Rasterize exact world-space road splines at 1.0u resolution (~3.5u road width -> 1.75u half-width)
        margin = 4.0
        for pts in raw.road_polylines:
            for (ax, az), (bx, bz) in zip(pts, pts[1:]):
                if max(ax, bx) < x_min - margin or min(ax, bx) > x_max + margin:
                    continue
                if max(az, bz) < z_min - margin or min(az, bz) > z_max + margin:
                    continue
                rasterize_segment_into_mask(road_64, ax - cx_w, az - cz_w, bx - cx_w, bz - cz_w, half_width=1.75)

        # Slice exact sub-tile entities inside the 64x64u box
        p_obs: List[Tuple[float, float, float, int, int]] = []
        if len(obs_xy) > 0:
            m_o = (obs_xy[:, 0] >= x_min) & (obs_xy[:, 0] < x_max) & (obs_xy[:, 1] >= z_min) & (obs_xy[:, 1] < z_max)
            for idx_e in np.nonzero(m_o)[0].tolist():
                wx, wz, rad, kind, flags = raw.obstacles[idx_e]
                p_obs.append((wx - cx_w, wz - cz_w, rad, kind, flags))

        p_lights: List[Tuple[float, float, float, int, int]] = []
        if len(light_xy) > 0:
            m_l = (light_xy[:, 0] >= x_min) & (light_xy[:, 0] < x_max) & (light_xy[:, 1] >= z_min) & (light_xy[:, 1] < z_max)
            for idx_e in np.nonzero(m_l)[0].tolist():
                wx, wz, rad, kind, flags = raw.lights[idx_e]
                p_lights.append((wx - cx_w, wz - cz_w, rad, kind, flags))

        p_webs: List[Tuple[float, float, float, int, int]] = _collect_web_turf_records(tiles_16)
        if len(web_xy) > 0:
            m_w = (web_xy[:, 0] >= x_min) & (web_xy[:, 0] < x_max) & (web_xy[:, 1] >= z_min) & (web_xy[:, 1] < z_max)
            for idx_e in np.nonzero(m_w)[0].tolist():
                wx, wz, rad, kind, flags = raw.webs[idx_e]
                p_webs.append((wx - cx_w, wz - cz_w, rad, kind, flags))

        rec = finalize_arena(
            arena_id=0,  # Assigned sequentially after parallel collection
            split=split_id,
            shard=shard_id,
            source=source_id,
            archetype=ARCHETYPE_TO_ID[arch_name],
            source_world_id=world_id,
            passable_mask=passable_64,
            road_mask=road_64,
            web_mask=web_64,
            obstacles=p_obs,
            lights=p_lights,
            webs=p_webs,
        )
        if rec is None:
            continue
        out.append(rec)
        used_centers.append((tx0 + 8, ty0 + 8))

    return out


def _generate_and_extract_one_world(
    dst_bin: Path,
    tmp_parent: Path,
    shard: str,
    split_id: int,
    world_id: int,
    port: int,
    patches_per_world: int,
    seed: int,
    timeout_sec: float = 90.0,
) -> Tuple[bool, List[ArenaRecord], str]:
    """Run one offline DST server worldgen, parse exact sub-tile patches, and delete temp save."""
    if is_shutting_down():
        return False, [], "shutdown requested"
    tmp_root = Path(tempfile.mkdtemp(prefix=f"wg_{shard}_{world_id}_", dir=str(tmp_parent)))
    t0 = time.monotonic()
    proc: Optional[subprocess.Popen] = None
    try:
        cluster_dir = tmp_root / "dst-gen" / "ArenaGen"
        shard_dir = cluster_dir / "Master"
        shard_dir.mkdir(parents=True, exist_ok=True)
        (cluster_dir / "cluster.ini").write_text(
            "[GAMEPLAY]\ngame_mode = survival\nmax_players = 1\npvp = false\n"
            "[NETWORK]\ncluster_name = ArenaGen\noffline_cluster = true\nlan_only_cluster = true\n"
            "[SHARD]\nshard_enabled = false\n[MISC]\nconsole_enabled = true\n",
            encoding="utf-8",
        )
        (cluster_dir / "cluster_token.txt").write_text("offline_dummy_token\n", encoding="utf-8")
        (shard_dir / "server.ini").write_text(
            f"[NETWORK]\nserver_port = {port}\n[SHARD]\nis_master = true\n"
            f"[STEAM]\nmaster_server_port = {27100 + (port % 4000)}\n"
            f"authentication_port = {31100 + (port % 4000)}\n",
            encoding="utf-8",
        )
        if shard == "caves":
            (shard_dir / "worldgenoverride.lua").write_text(
                'return {\n    override_enabled = true,\n    preset = "DST_CAVE",\n}\n',
                encoding="utf-8",
            )

        proc = spawn_child_process(
            [
                str(dst_bin),
                "-persistent_storage_root",
                str(tmp_root),
                "-conf_dir",
                "dst-gen",
                "-cluster",
                "ArenaGen",
                "-shard",
                "Master",
                "-bind_ip",
                "127.0.0.1",
                "-port",
                str(port),
                "-skip_update_server_mods",
            ],
            cwd=str(dst_bin.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=(os.name != "nt"),
            _popen=subprocess.Popen,
        )

        saved_file: Optional[Path] = None
        pattern = str(shard_dir / "save" / "session" / "*" / "000000*.meta")
        while time.monotonic() - t0 < timeout_sec:
            if is_shutting_down():
                break
            metas = glob.glob(pattern)
            if metas:
                cand = Path(metas[0][:-5])
                if cand.is_file() and cand.stat().st_size > 100_000:
                    saved_file = cand
                    break
            if poll_child_process(proc) is not None:
                metas = glob.glob(pattern)
                if metas:
                    cand = Path(metas[0][:-5])
                    if cand.is_file() and cand.stat().st_size > 100_000:
                        saved_file = cand
                break
            time.sleep(0.15)

        stop_child_process(proc, graceful_timeout=0.0 if is_shutting_down() else 5.0)
        if saved_file is None:
            return False, [], f"no save produced within {time.monotonic() - t0:.1f}s"

        raw = parse_worldgen_save_entities(saved_file, expected_shard=shard)
        patches = extract_patches_from_raw_world(
            raw,
            split_id=split_id,
            world_id=world_id,
            patches_target=patches_per_world,
            seed=seed,
        )
        dt = time.monotonic() - t0
        return True, patches, f"world={world_id} {raw.width}x{raw.height} obs={len(raw.obstacles)} patches={len(patches)} ({dt:.1f}s)"
    except Exception as exc:
        return False, [], f"error: {exc}"
    finally:
        if proc is not None:
            stop_child_process(proc, graceful_timeout=0.0)
        shutil.rmtree(tmp_root, ignore_errors=True)


def run_worldgen_batch(
    *,
    tmp_parent: Path,
    jobs: Sequence[Tuple[str, int, int, int]],  # (shard, split_id, world_id, patches_per_world)
    workers: int,
    seed: int,
) -> Dict[Tuple[str, int], Tuple[List[ArenaRecord], List[int]]]:
    """Run offline DST worldgen jobs in parallel, returning `(arenas, world_ids)` per `(shard, split_id)`."""
    if not jobs:
        return {}
    ensure_win32_process_job()
    dst_bin = resolve_dst_server_bin()
    tmp_parent.mkdir(parents=True, exist_ok=True)

    # LAN-only DST servers require server_port in [10998, 11018]; use [11002..11017]
    n_workers = max(1, min(workers, 12, len(jobs)))
    slot_pool: "queue.Queue[int]" = queue.Queue()
    for s in range(n_workers):
        slot_pool.put(s)

    results: Dict[Tuple[str, int], Tuple[List[ArenaRecord], List[int]]] = {}

    def _run_job(job: Tuple[str, int, int, int]) -> Tuple[str, int, int, bool, List[ArenaRecord], str]:
        shard, split_id, world_id, patches_per_world = job
        slot = slot_pool.get()
        try:
            port = 11002 + slot
            for _ in range(3):
                ok, patches, info = _generate_and_extract_one_world(
                    dst_bin=dst_bin,
                    tmp_parent=tmp_parent,
                    shard=shard,
                    split_id=split_id,
                    world_id=world_id,
                    port=port,
                    patches_per_world=patches_per_world,
                    seed=seed,
                )
                if ok and patches:
                    return shard, split_id, world_id, True, patches, info
            return shard, split_id, world_id, False, [], info
        finally:
            slot_pool.put(slot)

    print(f"[worldgen] Running {len(jobs)} offline DST worldgen jobs across {n_workers} workers...", flush=True)
    t0 = time.monotonic()
    done = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_run_job, job) for job in jobs]
            for fut in concurrent.futures.as_completed(futs):
                shard, split_id, world_id, ok, patches, info = fut.result()
                done += 1
                if ok:
                    bucket = results.setdefault((shard, split_id), ([], []))
                    bucket[0].extend(patches)
                    bucket[1].append(world_id)
                    if done % 6 == 0 or done == len(jobs):
                        print(f"[worldgen] {done}/{len(jobs)} ok ({time.monotonic() - t0:.1f}s) | {info}", flush=True)
                else:
                    print(f"[worldgen] FAILED {shard} world={world_id}: {info}", file=sys.stderr, flush=True)
    finally:
        terminate_registered_children()
        shutil.rmtree(tmp_parent, ignore_errors=True)

    # Sort deterministically by source_world_id so output binary is reproducible
    for key in results:
        arenas_list, wids = results[key]
        arenas_list.sort(key=lambda a: (a.source_world_id, a.archetype))
        wids.sort()
    return results


# ---------------------------------------------------------------------------
# Source C: Clean procedural / controlled benchmark arenas
# ---------------------------------------------------------------------------
def _make_benchmark_arena(
    bench_kind: str,
    *,
    arena_id: int,
    split_id: int,
    world_id: int,
    canonical: bool,
    rng: random.Random,
) -> Optional[ArenaRecord]:
    """Generate one controlled benchmark arena (canonical or jittered variant)."""
    source_id = SOURCE_TO_ID["procedural_benchmark"]
    xs = ORIGIN_X + np.arange(GRID_DIM, dtype=np.float32) + 0.5
    zs = ORIGIN_Z + np.arange(GRID_DIM, dtype=np.float32) + 0.5
    gx, gz = np.meshgrid(xs, zs)

    passable = np.ones((GRID_DIM, GRID_DIM), dtype=bool)
    road = np.zeros((GRID_DIM, GRID_DIM), dtype=bool)
    web = np.zeros((GRID_DIM, GRID_DIM), dtype=bool)
    obstacles: List[Tuple[float, float, float, int, int]] = []
    lights: List[Tuple[float, float, float, int, int]] = []
    webs: List[Tuple[float, float, float, int, int]] = []
    preferred_spawns: List[Tuple[float, float]] = []
    tag = bench_kind if canonical else None

    if bench_kind == "bench_open_field":
        shard_id = SHARD_TO_ID["surface"]
        arch_id = ARCHETYPE_TO_ID["surface_open_field"]
        # Exact match for combat-trial flat open surface arena (compass ring at 12..20u)
        preferred_spawns = [
            (0.0, 0.0),
            (12.0, 0.0), (0.0, 16.0), (-20.0, 0.0), (0.0, -14.0),
            (12.7, 12.7), (-14.0, 14.0), (16.0, -16.0), (-16.0, -16.0),
        ]
        if not canonical and rng.random() < 0.35:
            # Optional road strip along one side for speed-bonus variety
            ry = rng.uniform(-18.0, 18.0)
            rasterize_segment_into_mask(road, -32.0, ry, 32.0, ry + rng.uniform(-6.0, 6.0), half_width=2.0)

    elif bench_kind == "bench_open_field_campfire":
        shard_id = SHARD_TO_ID["surface"]
        arch_id = ARCHETYPE_TO_ID["surface_open_field"]
        cx_f = 0.0 if canonical else rng.uniform(-3.0, 3.0)
        cz_f = 0.0 if canonical else rng.uniform(-3.0, 3.0)
        obstacles.append((cx_f, cz_f, 0.20, OBS_SMALL_BLOCKER, OBS_FLAG_SMALL_OBSTACLE))
        lights.append((cx_f, cz_f, 5.00, LIGHT_CAMPFIRE, LIGHT_FLAG_ALWAYS_ON))
        preferred_spawns = [
            (cx_f + 3.0, cz_f),
            (cx_f + 15.0, cz_f), (cx_f, cz_f + 16.0), (cx_f - 18.0, cz_f), (cx_f, cz_f - 15.0),
        ]

    elif bench_kind == "bench_coastal_peninsula":
        shard_id = SHARD_TO_ID["surface"]
        arch_id = ARCHETYPE_TO_ID["surface_coast"]
        rot = 0 if canonical else rng.randint(0, 3)
        half_w = 11.5 if canonical else rng.uniform(9.5, 14.0)
        tip_x = 20.0 if canonical else rng.uniform(16.0, 23.0)
        wave_amp = 2.0 if canonical else rng.uniform(1.0, 3.5)
        wave_freq = 0.14 if canonical else rng.uniform(0.10, 0.20)
        # Rotate coordinates
        if rot == 0:
            ux, uz = gx, gz
        elif rot == 1:
            ux, uz = -gx, gz
        elif rot == 2:
            ux, uz = gz, gx
        else:
            ux, uz = -gz, gx
        edge_w = half_w + wave_amp * np.sin(ux * wave_freq)
        # Taper tip smoothly at ux > tip_x - 8
        taper = np.where(ux > tip_x - 8.0, np.maximum(0.0, 1.0 - ((ux - (tip_x - 8.0)) / 9.5) ** 2), 1.0)
        passable = (ux <= tip_x) & (np.abs(uz) <= edge_w * np.sqrt(np.maximum(taper, 0.0)))
        # Add 4..8 coastal boulders & trees near land edge
        n_obs = 6 if canonical else rng.randint(4, 9)
        for k in range(n_obs):
            ang_x = -24.0 + k * (38.0 / max(1, n_obs)) + (0.0 if canonical else rng.uniform(-2.0, 2.0))
            side = 1.0 if (k % 2 == 0) else -1.0
            oz_u = side * (half_w * 0.62 if canonical else rng.uniform(half_w * 0.45, half_w * 0.72))
            lx, lz = (ang_x, oz_u) if rot == 0 else ((-ang_x, oz_u) if rot == 1 else ((oz_u, ang_x) if rot == 2 else (oz_u, -ang_x)))
            ix, iz = int(math.floor(lx - ORIGIN_X)), int(math.floor(lz - ORIGIN_Z))
            if 0 <= ix < GRID_DIM and 0 <= iz < GRID_DIM and passable[iz, ix]:
                if k % 3 == 0:
                    obstacles.append((lx, lz, 1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE))
                else:
                    obstacles.append((lx, lz, 0.25, OBS_TREE, OBS_FLAG_DESTRUCTIBLE))

    elif bench_kind == "bench_dense_forest_grove":
        shard_id = SHARD_TO_ID["surface"]
        arch_id = ARCHETYPE_TO_ID["surface_forest"]
        clear_r = 7.5 if canonical else rng.uniform(6.0, 9.5)
        road_z = -18.0 if canonical else rng.uniform(-22.0, -14.0)
        rasterize_segment_into_mask(road, -32.0, road_z, 32.0, road_z + (2.0 if canonical else rng.uniform(-4.0, 4.0)), half_width=2.0)
        # Poisson-like dense forest trees outside central clearing and off road
        n_trees = 52 if canonical else rng.randint(40, 72)
        for _ in range(n_trees * 5):
            if len(obstacles) >= n_trees:
                break
            tx = rng.uniform(-29.5, 29.5)
            tz = rng.uniform(-29.5, 29.5)
            if math.hypot(tx, tz) < clear_r:
                continue
            if abs(tz - road_z) < 3.0:
                continue
            if any(math.hypot(tx - ox, tz - oz) < 2.2 for ox, oz, _, _, _ in obstacles):
                continue
            obstacles.append((tx, tz, 0.25, OBS_TREE, OBS_FLAG_DESTRUCTIBLE))
        # Add 2 boulders on the perimeter
        for bx, bz in ((-12.0, 12.0), (14.0, 10.0)):
            if not canonical:
                bx += rng.uniform(-3.0, 3.0)
                bz += rng.uniform(-3.0, 3.0)
            obstacles.append((bx, bz, 1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE))
        preferred_spawns = [(0.0, 0.0), (0.0, road_z)]

    elif bench_kind == "bench_ruins_pillar_room":
        shard_id = SHARD_TO_ID["caves"]
        arch_id = ARCHETYPE_TO_ID["caves_ruins_room"]
        rx = 24.0 if canonical else rng.uniform(21.0, 27.0)
        rz = 24.0 if canonical else rng.uniform(21.0, 27.0)
        exp_p = 3.2 if canonical else rng.uniform(2.4, 4.2)
        passable = ((np.abs(gx) / rx) ** exp_p + (np.abs(gz) / rz) ** exp_p) <= 1.0
        # Entry tongue on south (or random cardinal side)
        side = 0 if canonical else rng.randint(0, 3)
        if side == 0:
            passable |= (np.abs(gx) <= 5.0) & (gz <= -16.0) & (gz >= -29.0)
        elif side == 1:
            passable |= (np.abs(gx) <= 5.0) & (gz >= 16.0) & (gz <= 29.0)
        elif side == 2:
            passable |= (np.abs(gz) <= 5.0) & (gx <= -16.0) & (gx >= -29.0)
        else:
            passable |= (np.abs(gz) <= 5.0) & (gx >= 16.0) & (gx <= 29.0)

        # 4 permanent pillar_ruins (r=2.35, CHARGE_BARRIER)
        p_off = 12.0 if canonical else rng.uniform(10.5, 13.5)
        for sx_s in (-1.0, 1.0):
            for sz_s in (-1.0, 1.0):
                px = sx_s * p_off + (0.0 if canonical else rng.uniform(-1.2, 1.2))
                pz = sz_s * p_off + (0.0 if canonical else rng.uniform(-1.2, 1.2))
                obstacles.append((px, pz, 2.35, OBS_PILLAR, OBS_FLAG_CHARGE_BARRIER))
                rasterize_circle_into_mask(passable, px, pz, 3.0)

        # Perimeter ruins statues & walls
        for stx, stz in ((-18.0, 0.0), (18.0, 0.0), (0.0, 18.5)):
            if not canonical:
                stx += rng.uniform(-2.0, 2.0)
                stz += rng.uniform(-2.0, 2.0)
            ix, iz = int(math.floor(stx - ORIGIN_X)), int(math.floor(stz - ORIGIN_Z))
            if 0 <= ix < GRID_DIM and 0 <= iz < GRID_DIM and passable[iz, ix]:
                obstacles.append((stx, stz, 0.66, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE))

        # Flower cave ambient lights + nightmarelight
        flower_coords = [(-6.0, -8.0, 8.19), (7.0, 8.0, 12.54), (-8.0, 9.0, 8.19), (9.0, -6.0, 8.19)]
        for fx, fz, fr in flower_coords:
            if not canonical:
                fx += rng.uniform(-3.0, 3.0)
                fz += rng.uniform(-3.0, 3.0)
            lights.append((fx, fz, fr, LIGHT_FLOWER_MULTI if fr > 10.0 else LIGHT_FLOWER_SINGLE, LIGHT_FLAG_FLOWER_CYCLE))
        nlx, nlz = (0.0, 15.0) if canonical else (rng.uniform(-5.0, 5.0), rng.uniform(12.0, 16.0))
        obstacles.append((nlx, nlz, 1.00, OBS_STRUCTURE, OBS_FLAG_SPAWNER))
        lights.append((nlx, nlz, 6.00, LIGHT_NIGHTMARELIGHT, LIGHT_FLAG_NIGHTMARE_CYCLE))
        preferred_spawns = [(0.0, 0.0), (0.0, -18.0)]

    elif bench_kind == "bench_labyrinth_web_bridge":
        shard_id = SHARD_TO_ID["caves"]
        arch_id = ARCHETYPE_TO_ID["caves_labyrinth_bridge"]
        horiz = True if canonical else (rng.random() < 0.5)
        bw = 5.5 if canonical else rng.uniform(4.5, 7.0)  # total bridge width = 9..14u
        ux, uz = (gx, gz) if horiz else (gz, gx)
        # Main bridge corridor + two slightly wider end landings
        passable = (np.abs(uz) <= bw) & (np.abs(ux) <= 29.0)
        passable |= (np.abs(ux) >= 19.0) & (np.abs(ux) <= 29.0) & (np.abs(uz) <= bw + 4.5)
        # Dropperweb creep zones across the bridge
        web_positions = [(-8.0, 0.0), (8.0, 0.0)] if canonical else [
            (rng.uniform(-14.0, -4.0), rng.uniform(-1.5, 1.5)),
            (rng.uniform(4.0, 14.0), rng.uniform(-1.5, 1.5)),
        ]
        for wx_u, wz_u in web_positions:
            wx, wz = (wx_u, wz_u) if horiz else (wz_u, wx_u)
            webs.append((wx, wz, 5.00, WEB_DROPPERWEB, WEB_FLAG_TRIGGERS_SPAWN))
        # Ruins walls framing the bridge entrances & flower lights at landings
        for ex_u in (-24.0, 24.0):
            for ez_u in (-(bw + 2.5), (bw + 2.5)):
                ox, oz = (ex_u, ez_u) if horiz else (ez_u, ex_u)
                obstacles.append((ox, oz, 0.50, OBS_STATUE_WALL, OBS_FLAG_DESTRUCTIBLE))
            lx, lz = (ex_u, 0.0) if horiz else (0.0, ex_u)
            lights.append((lx, lz, 8.19, LIGHT_FLOWER_SINGLE, LIGHT_FLAG_FLOWER_CYCLE))
        preferred_spawns = [(-22.0, 0.0), (0.0, 0.0), (22.0, 0.0)] if horiz else [(0.0, -22.0), (0.0, 0.0), (0.0, 22.0)]

    elif bench_kind == "bench_stalagmite_corridor":
        shard_id = SHARD_TO_ID["caves"]
        arch_id = ARCHETYPE_TO_ID["caves_stalagmite"]
        horiz = True if canonical else (rng.random() < 0.5)
        cw = 11.0 if canonical else rng.uniform(9.5, 13.5)
        curve_amp = 4.0 if canonical else rng.uniform(2.0, 6.0)
        ux, uz = (gx, gz) if horiz else (gz, gx)
        centerline = curve_amp * np.sin(ux * 0.11)
        passable = (np.abs(uz - centerline) <= cw) & (np.abs(ux) <= 29.0)
        # Place 14..22 stalagmites (r=1.0) along corridor leaving >= 4.5u central passage
        n_stal = 18 if canonical else rng.randint(14, 24)
        for _ in range(n_stal * 6):
            if len(obstacles) >= n_stal:
                break
            su = rng.uniform(-26.0, 26.0)
            cl = curve_amp * math.sin(su * 0.11)
            side_sign = 1.0 if rng.random() < 0.5 else -1.0
            sv = cl + side_sign * rng.uniform(2.8, cw - 1.8)
            ox, oz = (su, sv) if horiz else (sv, su)
            if any(math.hypot(ox - ex, oz - ez) < 2.8 for ex, ez, _, _, _ in obstacles):
                continue
            obstacles.append((ox, oz, 1.00, OBS_ROCK, OBS_FLAG_DESTRUCTIBLE))
        # Flower lights along corridor
        for lu in (-18.0, 0.0, 18.0):
            lv = curve_amp * math.sin(lu * 0.11) + (3.5 if lu == 0.0 else -3.5)
            lx, lz = (lu, lv) if horiz else (lv, lu)
            lights.append((lx, lz, 8.19, LIGHT_FLOWER_SINGLE, LIGHT_FLAG_FLOWER_CYCLE))
        preferred_spawns = [(-22.0, curve_amp * math.sin(-22.0 * 0.11)), (0.0, 0.0), (22.0, curve_amp * math.sin(22.0 * 0.11))]
        if not horiz:
            preferred_spawns = [(z, x) for x, z in preferred_spawns]
    else:
        raise ValueError(f"Unknown benchmark kind: {bench_kind}")

    return finalize_arena(
        arena_id=arena_id,
        split=split_id,
        shard=shard_id,
        source=source_id,
        archetype=arch_id,
        source_world_id=world_id,
        passable_mask=passable,
        road_mask=road,
        web_mask=web,
        obstacles=obstacles,
        lights=lights,
        webs=webs,
        preferred_spawns=preferred_spawns,
        benchmark_tag=tag,
    )


BENCHMARK_KINDS: Tuple[str, ...] = (
    "bench_open_field",
    "bench_open_field_campfire",
    "bench_coastal_peninsula",
    "bench_dense_forest_grove",
    "bench_ruins_pillar_room",
    "bench_labyrinth_web_bridge",
    "bench_stalagmite_corridor",
)


def generate_procedural_benchmarks(
    split_name: str,
    variants_per_kind: int,
    include_canonical: bool,
    next_id: int,
    seed: int,
) -> Tuple[List[ArenaRecord], List[int], int]:
    """Generate seed-disjoint controlled benchmark arenas for a split."""
    split_id = SPLIT_TO_ID[split_name]
    base_world_id = {0: 50_000, 1: 60_000, 2: 70_000}[split_id]
    arenas: List[ArenaRecord] = []
    world_ids: List[int] = []
    wid_cursor = base_world_id

    for kind in BENCHMARK_KINDS:
        if include_canonical:
            rng = random.Random(f"canonical:{kind}")
            rec = _make_benchmark_arena(
                kind,
                arena_id=next_id,
                split_id=split_id,
                world_id=wid_cursor,
                canonical=True,
                rng=rng,
            )
            assert rec is not None, f"Canonical benchmark {kind} failed validation!"
            arenas.append(rec)
            world_ids.append(wid_cursor)
            wid_cursor += 1
            next_id += 1

        for v in range(variants_per_kind):
            wid = wid_cursor
            wid_cursor += 1
            for retry in range(5):
                rng = random.Random(f"proc:{seed}:{split_name}:{kind}:{v}:{retry}")
                rec = _make_benchmark_arena(
                    kind,
                    arena_id=next_id,
                    split_id=split_id,
                    world_id=wid,
                    canonical=False,
                    rng=rng,
                )
                if rec is not None:
                    arenas.append(rec)
                    world_ids.append(wid)
                    next_id += 1
                    break

    return arenas, world_ids, next_id


# ---------------------------------------------------------------------------
# Full extraction pipeline & manifest builder
# ---------------------------------------------------------------------------
def build_arena_bank(
    *,
    dataset_dir: Path,
    out_dir: Path,
    map_counts: Dict[str, int],        # per shard per split: {"train": 900, "val": 90, "test": 90}
    wg_worlds: Dict[str, int],         # worlds per shard per split: {"train": 16, "val": 4, "test": 4}
    wg_patches_per_world: Dict[str, int],  # {"train": 40, "val": 48, "test": 48}
    bench_variants: Dict[str, int],    # variants per benchmark kind: {"train": 18, "val": 6, "test": 6}
    workers: int = 12,
    seed: int = 20261225,
    skip_worldgen: bool = False,
) -> Dict[str, Any]:
    """Run the full split-disjoint extraction pipeline and write `.bin` banks + `manifest.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_wg_dir = out_dir / "_tmp_worldgen"

    # 1. Run all offline DST worldgen saves up front (strictly disjoint world IDs per split)
    wg_results: Dict[Tuple[str, int], Tuple[List[ArenaRecord], List[int]]] = {}
    if not skip_worldgen:
        wg_jobs: List[Tuple[str, int, int, int]] = []
        # Disjoint world_id ranges:
        # surface: train 10000+, val 20000+, test 30000+
        # caves:   train 11000+, val 21000+, test 31000+
        base_map = {
            ("surface", 0): 10_000,
            ("surface", 1): 20_000,
            ("surface", 2): 30_000,
            ("caves", 0): 11_000,
            ("caves", 1): 21_000,
            ("caves", 2): 31_000,
        }
        for shard in SHARD_NAMES:
            for split_name in SPLIT_NAMES:
                split_id = SPLIT_TO_ID[split_name]
                n_worlds = wg_worlds.get(split_name, 0)
                ppw = wg_patches_per_world.get(split_name, 32)
                base_wid = base_map[(shard, split_id)]
                for i in range(n_worlds):
                    wg_jobs.append((shard, split_id, base_wid + i, ppw))
        wg_results = run_worldgen_batch(
            tmp_parent=tmp_wg_dir,
            jobs=wg_jobs,
            workers=workers,
            seed=seed,
        )

    # 2. Assemble splits sequentially with globally unique arena IDs
    next_id = 0
    splits_meta: Dict[str, Any] = {}
    provenance: Dict[str, Dict[str, Any]] = {}
    canonical_benchmarks: Dict[str, Dict[str, int]] = {}

    for split_name in SPLIT_NAMES:
        split_id = SPLIT_TO_ID[split_name]
        split_arenas: List[ArenaRecord] = []
        prov_entry: Dict[str, Any] = {
            "map_dataset_10k": {"surface": [], "caves": []},
            "worldgen_save": {"surface": [], "caves": []},
            "procedural_benchmark": [],
        }

        # Source A: 10k map_dataset cutouts
        for shard in SHARD_NAMES:
            cnt = map_counts.get(split_name, 0)
            if cnt > 0:
                print(f"[{split_name}] Extracting {cnt} map_dataset_10k {shard} cutouts...", flush=True)
                recs, wids, next_id = extract_from_map_dataset(
                    dataset_dir=dataset_dir,
                    split_name=split_name,
                    shard=shard,
                    target_count=cnt,
                    next_id=next_id,
                    seed=seed,
                )
                split_arenas.extend(recs)
                prov_entry["map_dataset_10k"][shard] = wids

        # Source B: Real sub-tile worldgen patches
        for shard in SHARD_NAMES:
            recs_wg, wids_wg = wg_results.get((shard, split_id), ([], []))
            for rec in recs_wg:
                rec.arena_id = next_id
                next_id += 1
                split_arenas.append(rec)
            prov_entry["worldgen_save"][shard] = wids_wg

        # Source C: Controlled procedural benchmark arenas
        include_canon = split_name in ("val", "test")
        recs_b, wids_b, next_id = generate_procedural_benchmarks(
            split_name=split_name,
            variants_per_kind=bench_variants.get(split_name, 0),
            include_canonical=include_canon,
            next_id=next_id,
            seed=seed,
        )
        split_arenas.extend(recs_b)
        prov_entry["procedural_benchmark"] = wids_b
        if include_canon:
            canonical_benchmarks[split_name] = {
                rec.benchmark_tag: rec.arena_id for rec in recs_b if rec.benchmark_tag
            }

        # Validate every single arena before writing
        for rec in split_arenas:
            errs = validate_arena_record(rec)
            if errs:
                raise RuntimeError(f"Arena validation failed for id={rec.arena_id} ({split_name}): {errs}")

        # Write compact binary file
        bin_path = out_dir / f"{split_name}.bin"
        file_stats = write_arena_bank(bin_path, split_id, split_arenas)

        by_shard = Counter(SHARD_NAMES[a.shard] for a in split_arenas)
        by_source = Counter(SOURCE_NAMES[a.source] for a in split_arenas)
        by_arch = Counter(ARCHETYPE_NAMES[a.archetype] for a in split_arenas)

        file_stats["by_shard"] = dict(sorted(by_shard.items()))
        file_stats["by_source"] = dict(sorted(by_source.items()))
        file_stats["by_archetype"] = {name: by_arch.get(name, 0) for name in ARCHETYPE_NAMES if by_arch.get(name, 0) > 0}
        splits_meta[split_name] = file_stats
        provenance[split_name] = prov_entry

        print(
            f"[{split_name}] Wrote {bin_path.name}: {len(split_arenas)} arenas, "
            f"{file_stats['bytes']/1e6:.2f} MB, obs={file_stats['num_obstacles']}, "
            f"lights={file_stats['num_lights']}, webs={file_stats['num_webs']}, "
            f"spawns={file_stats['num_spawns']}, sha256={file_stats['sha256'][:16]}...",
            flush=True,
        )

    # Assert strict source world disjointness across all splits before writing manifest
    for src_key in ("map_dataset_10k", "worldgen_save"):
        for shard in SHARD_NAMES:
            s_train = set(provenance["train"][src_key][shard])
            s_val = set(provenance["val"][src_key][shard])
            s_test = set(provenance["test"][src_key][shard])
            if (s_train & s_val) or (s_train & s_test) or (s_val & s_test):
                raise RuntimeError(f"Split leakage detected in {src_key}/{shard}!")
    b_train = set(provenance["train"]["procedural_benchmark"])
    b_val = set(provenance["val"]["procedural_benchmark"])
    b_test = set(provenance["test"]["procedural_benchmark"])
    if (b_train & b_val) or (b_train & b_test) or (b_val & b_test):
        raise RuntimeError("Split leakage detected in procedural_benchmark world IDs!")

    splits_json_path = dataset_dir / "splits.json"
    splits_json_sha = (
        hashlib.sha256(splits_json_path.read_bytes()).hexdigest()
        if splits_json_path.is_file()
        else None
    )

    manifest: Dict[str, Any] = {
        "format": {
            "magic": MAGIC.decode("ascii"),
            "version": FORMAT_VERSION,
            "endianness": "little",
            "header_bytes": HEADER_SIZE,
            "arena_stride_bytes": ARENA_STRIDE,
            "obstacle_stride_bytes": SUBREC_STRIDE,
            "light_stride_bytes": SUBREC_STRIDE,
            "web_stride_bytes": SUBREC_STRIDE,
            "spawn_stride_bytes": SUBREC_STRIDE,
            "arena_size_u": ARENA_SIZE_U,
            "grid_res_u": GRID_RES_U,
            "grid_dim": GRID_DIM,
            "origin_x": ORIGIN_X,
            "origin_z": ORIGIN_Z,
            "bitgrid_layout": "row-major uint64[64] indexed by iz=floor(z+32), bit ix=floor(x+32)",
            "header_layout": "<8s12I8s: magic[8], version:u32, split:u32, num_arenas:u32, num_obstacles:u32, num_lights:u32, num_webs:u32, num_spawns:u32, arena_stride:u32, obstacle_stride:u32, light_stride:u32, web_stride:u32, spawn_stride:u32, reserved[8]",
            "arena_record_layout": "<IBBBBfffffI8I + 3*64Q: id:u32, split:u8, shard:u8, source:u8, archetype:u8, size_u:f32, grid_res:f32, origin_x:f32, origin_z:f32, passable_frac:f32, source_world_id:u32, obs_off:u32, obs_cnt:u32, light_off:u32, light_cnt:u32, web_off:u32, web_cnt:u32, spawn_off:u32, spawn_cnt:u32, passable_grid:[u64;64], road_grid:[u64;64], web_grid:[u64;64]",
            "obstacle_record_layout": "<fffBBH: x:f32, z:f32, radius:f32, kind:u8, flags:u8, reserved:u16",
            "light_record_layout": "<fffBBH: x:f32, z:f32, radius:f32, kind:u8, flags:u8, reserved:u16",
            "web_record_layout": "<fffBBH: x:f32, z:f32, radius:f32, kind:u8, flags:u8, reserved:u16",
            "spawn_record_layout": "<fffBBH: x:f32, z:f32, clearance:f32, role:u8, flags:u8, reserved:u16",
        },
        "enums": {
            "splits": list(SPLIT_NAMES),
            "shards": list(SHARD_NAMES),
            "sources": list(SOURCE_NAMES),
            "archetypes": list(ARCHETYPE_NAMES),
            "obstacle_kinds": list(OBSTACLE_KIND_NAMES),
            "obstacle_flags": OBSTACLE_FLAG_BITS,
            "light_kinds": list(LIGHT_KIND_NAMES),
            "light_flags": LIGHT_FLAG_BITS,
            "web_kinds": list(WEB_KIND_NAMES),
            "web_flags": {"triggers_spawn": WEB_FLAG_TRIGGERS_SPAWN},
            "spawn_roles": list(SPAWN_ROLE_NAMES),
            "spawn_flags": SPAWN_FLAG_BITS,
        },
        "seed": seed,
        "map_dataset_taxonomy_hash": TAXONOMY_HASH,
        "map_dataset_splits_sha256": splits_json_sha,
        "total_arenas": sum(s["num_arenas"] for s in splits_meta.values()),
        "splits": splits_meta,
        "canonical_benchmarks": canonical_benchmarks,
        "provenance_world_ids": provenance,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=False) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    print(f"[done] Wrote {manifest_path} (SHA-256: {manifest_sha})", flush=True)
    return {"manifest_path": str(manifest_path), "manifest_sha256": manifest_sha, "manifest": manifest}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build strictly split-disjoint combat arena banks for sim/dst-combat-sim."
    )
    parser.add_argument("--dataset-dir", type=Path, default=_REPO_ROOT / ".local" / "map_dataset")
    parser.add_argument("--out-dir", type=Path, default=_REPO_ROOT / ".local" / "combat_arenas")
    parser.add_argument("--map-train", type=int, default=900, help="10k map_dataset cutouts per shard for train.")
    parser.add_argument("--map-val", type=int, default=120, help="10k map_dataset cutouts per shard for val.")
    parser.add_argument("--map-test", type=int, default=120, help="10k map_dataset cutouts per shard for test.")
    parser.add_argument("--wg-train", type=int, default=16, help="Offline DST worldgen saves per shard for train.")
    parser.add_argument("--wg-val", type=int, default=4, help="Offline DST worldgen saves per shard for val.")
    parser.add_argument("--wg-test", type=int, default=4, help="Offline DST worldgen saves per shard for test.")
    parser.add_argument("--wg-patches-train", type=int, default=40, help="Sub-tile patches per train worldgen save.")
    parser.add_argument("--wg-patches-eval", type=int, default=48, help="Sub-tile patches per val/test worldgen save.")
    parser.add_argument("--bench-train", type=int, default=18, help="Procedural variants per benchmark kind for train.")
    parser.add_argument("--bench-eval", type=int, default=6, help="Procedural variants per benchmark kind for val/test.")
    parser.add_argument("--workers", type=int, default=12, help="Parallel offline DST worldgen workers.")
    parser.add_argument("--seed", type=int, default=20261225, help="Deterministic extraction seed.")
    parser.add_argument("--skip-worldgen", action="store_true", help="Skip live offline DST worldgen batch.")
    args = parser.parse_args(argv)

    build_arena_bank(
        dataset_dir=args.dataset_dir,
        out_dir=args.out_dir,
        map_counts={"train": args.map_train, "val": args.map_val, "test": args.map_test},
        wg_worlds={"train": args.wg_train, "val": args.wg_val, "test": args.wg_test},
        wg_patches_per_world={"train": args.wg_patches_train, "val": args.wg_patches_eval, "test": args.wg_patches_eval},
        bench_variants={"train": args.bench_train, "val": args.bench_eval, "test": args.bench_eval},
        workers=args.workers,
        seed=args.seed,
        skip_worldgen=args.skip_worldgen,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
