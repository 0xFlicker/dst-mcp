"""Canonical DST tile vocabulary, biome/POI taxonomies, and coordinate helpers.

Both Overworld (`surface`) and Caves (`caves`) default survival worlds are
generated at native tile dimensions (~425x425 up to ~477x477 tiles, 4 world
units per tile) and center-padded to 512x512 (`PAD_SIZE = 16 * 32`) for 1:1
tile-resolution UNet inference with zero resampling loss (rare >512 worldgen
outliers are filtered during dataset generation).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

# Native DST default world dimensions typically range from 425x425 up to ~477x477;
# 512 = 16 * 32 accommodates standard Overworld & Caves maps at exact 1:1 tile
# resolution with zero cropping and divisibility by 32 for a 5-stage UNet
# (rare >512 worldgen outliers are filtered during dataset generation).
NATIVE_SIZE = 425
PAD_SIZE = 512
FORMAT_VERSION = 2
TILE_SIZE_WORLD = 4.0

# ---------------------------------------------------------------------------
# WORLD_TILES vocabulary (compact IDs 0..N-1 for nn.Embedding)
# 0 = FOG / UNKNOWN (always masked to 0 in unrevealed areas)
# 1 = OTHER / UNMAPPED revealed tile
# 2+ = known DST WORLD_TILES numeric IDs (from constants.lua / tiledefs.lua)
# ---------------------------------------------------------------------------
KNOWN_WORLD_TILES: Tuple[int, ...] = (
    1,    # IMPASSABLE / VOID
    2,    # ROAD
    3,    # ROCKY
    4,    # DIRT
    5,    # SAVANNA
    6,    # GRASS
    7,    # FOREST
    8,    # MARSH
    9,    # WEB
    10,   # WOODFLOOR
    11,   # CARPET
    12,   # CHECKER
    13,   # CAVE
    14,   # FUNGUS
    15,   # SINKHOLE
    16,   # UNDERROCK
    17,   # MUD
    18,   # BRICK
    19,   # BRICK_GLOW
    20,   # TILES
    21,   # TILES_GLOW
    22,   # TRIM
    23,   # TRIM_GLOW
    24,   # FUNGUSRED
    25,   # FUNGUSGREEN
    30,   # DECIDUOUS
    31,   # DESERT_DIRT
    32,   # SCALE
    42,   # PEBBLEBEACH
    43,   # METEOR
    44,   # SHELLBEACH
    45,   # ARCHIVE
    46,   # FUNGUSMOON
    47,   # FARMING_SOIL
    201,  # OCEAN_COASTAL
    202,  # OCEAN_COASTAL_SHORE
    203,  # OCEAN_SWELL
    204,  # OCEAN_ROUGH
    205,  # OCEAN_BRINEPOOL
    206,  # OCEAN_BRINEPOOL_SHORE
    207,  # OCEAN_HAZARDOUS
    208,  # OCEAN_WATERLOGGED
    256,  # MONKEY_GROUND
    257,  # MONKEY_DOCK
    258,  # MOSAIC_GREY
    259,  # MOSAIC_RED
    260,  # MOSAIC_BLUE
    261,  # CARPET2
    262,  # VENT
)

WORLD_TILE_TO_VOCAB: Dict[int, int] = {
    tile_id: idx + 2 for idx, tile_id in enumerate(KNOWN_WORLD_TILES)
}
TILE_VOCAB_SIZE = len(KNOWN_WORLD_TILES) + 2  # 0=fog, 1=other_revealed, 2..=known

# Ocean and impassable tile sets (for passability & ocean biome masks)
OCEAN_COASTAL_TILES = frozenset({201, 202})
OCEAN_DEEP_TILES = frozenset({203, 204, 205, 206, 207, 208})
OCEAN_ALL_TILES = OCEAN_COASTAL_TILES | OCEAN_DEEP_TILES
IMPASSABLE_TILES = frozenset({0, 1, 255}) | OCEAN_ALL_TILES


def tile_id_to_vocab(tile_id: int) -> int:
    """Map raw DST WORLD_TILES integer to compact embedding index (>=1 for revealed)."""
    if tile_id <= 0:
        return 1
    return WORLD_TILE_TO_VOCAB.get(int(tile_id), 1)


def is_tile_passable(tile_id: int) -> bool:
    """Return True if a raw DST WORLD_TILES ID is walkable land/ground."""
    if tile_id <= 1 or tile_id == 255:
        return False
    if 201 <= tile_id <= 247:
        return False
    if tile_id >= 128 and tile_id <= 200:
        return False
    return True


def world_to_tile(
    x: float, z: float, width: int = NATIVE_SIZE, height: int = NATIVE_SIZE
) -> Tuple[int, int]:
    """Convert DST world (x, z) coordinates to native tile (tx, ty) indices.

    Matches DST's exact native GetTileCoordsAtPoint convention for both odd and
    even map widths/heights: tile (tx, ty) is centered at ((tx - W/2)*4, (ty - H/2)*4).
    """
    tx = int(math.floor(x / TILE_SIZE_WORLD + 0.5 + width / 2.0))
    ty = int(math.floor(z / TILE_SIZE_WORLD + 0.5 + height / 2.0))
    return tx, ty


def tile_to_world(
    tx: float, ty: float, width: int = NATIVE_SIZE, height: int = NATIVE_SIZE
) -> Tuple[float, float]:
    """Convert native tile (tx, ty) center to DST world (x, z) coordinates."""
    x = (tx - width / 2.0) * TILE_SIZE_WORLD
    z = (ty - height / 2.0) * TILE_SIZE_WORLD
    return x, z


def pad_offset(native_dim: int, pad_size: int = PAD_SIZE) -> int:
    """Center-padding offset from native tile index to padded UNet grid index."""
    return (pad_size - native_dim) // 2


# ---------------------------------------------------------------------------
# Overworld (surface) Taxonomy: 17 Biomes + 26 POIs = 43 Targets
# ---------------------------------------------------------------------------
SURFACE_BIOME_TASKS: Dict[str, Tuple[str, ...]] = {
    "biome_spawn_grassland": ("Make a pick",),
    "biome_pig_king": ("Speak to the king", "Speak to the king classic"),
    "biome_deciduous_other": ("For a nice walk", "Mole Colony Deciduous"),
    "biome_rocky_gold": ("Dig that rock", "Mole Colony Rocks"),
    "biome_savanna": ("Great Plains",),
    "biome_swamp": ("Squeltch",),
    "biome_forest": ("Forest hunters", "The hunters"),
    "biome_dragonfly_desert": ("Badlands",),
    "biome_oasis_desert": ("Lightning Bluff",),
    "biome_bees": ("Beeeees!", "Killer bees!", "Make a Beehat"),
    "biome_pig_village": ("Befriend the pigs",),
    "biome_spider_quarry": ("Kill the spiders",),
    "biome_mosaic_meadow": ("Magic meadow", "Frogs and bugs", "MooseBreedingTask"),
    "biome_lunar_island": (
        "MoonIsland_IslandShards",
        "MoonIsland_Beach",
        "MoonIsland_Forest",
        "MoonIsland_Baths",
        "MoonIsland_Mine",
        "MoonIsland_Fissures",
    ),
    # Derived directly from tile IDs during rasterization:
    "biome_ocean_coastal": (),
    "biome_ocean_deep": (),
    "biome_land_passable": (),
}

SURFACE_BIOMES: Tuple[str, ...] = tuple(SURFACE_BIOME_TASKS.keys())

# Each POI entry: (channel_name, prefabs_tuple, target_blur_sigma)
# Rare point POIs get sigma=3.0 tiles so gradients are well-conditioned at 1:1.
# Medium/cluster POIs get sigma=1.5; abundant foliage/rocks get sigma=0.0 (exact tile).
SURFACE_POI_DEFS: Tuple[Tuple[str, Tuple[str, ...], float], ...] = (
    ("poi_pigking", ("pigking",), 3.5),
    ("poi_pighouse", ("pighouse",), 2.0),
    ("poi_pigtorch", ("pigtorch",), 2.0),
    ("poi_grass", ("grass",), 0.0),
    ("poi_gold_rock", ("rock2",), 1.0),
    ("poi_boulder_rock", ("rock1", "rock_flintless", "rock_flintless_med", "rock_moon"), 0.0),
    ("poi_twigs", ("sapling", "sapling_moon", "twiggytree"), 0.0),
    ("poi_berrybush", ("berrybush", "berrybush2", "berrybush_juicy"), 0.0),
    ("poi_reeds", ("reeds",), 1.0),
    ("poi_trees_evergreen", ("evergreen", "evergreen_sparse"), 0.0),
    ("poi_trees_deciduous", ("deciduoustree",), 0.0),
    ("poi_beefalo", ("beefalo",), 2.0),
    ("poi_spiderden", ("spiderden",), 1.5),
    ("poi_tallbirdnest", ("tallbirdnest",), 1.5),
    ("poi_beehive", ("beehive", "wasphive"), 1.5),
    ("poi_walrus_camp", ("walrus_camp",), 3.0),
    ("poi_cave_entrance", ("cave_entrance", "cave_entrance_open"), 3.0),
    ("poi_wormhole", ("wormhole",), 3.0),
    ("poi_clockworks", ("bishop", "knight", "rook", "sculpture_rook", "sculpture_bishop", "sculpture_knight"), 2.5),
    ("poi_moonbase", ("moonbase",), 3.5),
    ("poi_glommer", ("statueglommer",), 3.5),
    ("poi_dragonfly", ("dragonfly_spawner", "lava_pond"), 3.0),
    ("poi_oasis", ("oasislake",), 3.5),
    ("poi_cactus", ("cactus", "oasis_cactus"), 1.0),
    ("poi_gravestone", ("gravestone", "mound"), 1.5),
    ("poi_resurrectionstone", ("resurrectionstone",), 3.5),
)

SURFACE_POIS: Tuple[str, ...] = tuple(name for name, _, _ in SURFACE_POI_DEFS)
SURFACE_TARGETS: Tuple[str, ...] = SURFACE_BIOMES + SURFACE_POIS

# ---------------------------------------------------------------------------
# Caves Taxonomy: 18 Biomes + 20 POIs = 38 Targets
# ---------------------------------------------------------------------------
CAVES_BIOME_TASKS: Dict[str, Tuple[str, ...]] = {
    "biome_mud": ("MudWorld", "MudCave", "MudLights", "MudPit", "MuddySacred"),
    "biome_ruins_all": (
        "LichenLand",
        "CaveJungle",
        "Residential",
        "Residential2",
        "Residential3",
        "Military",
        "MilitaryPits",
        "Sacred",
        "SacredAltar",
        "SacredDanger",
        "MoreAltars",
        "MuddySacred",
        "TheLabyrinth",
    ),
    "biome_ruins_wilds": ("LichenLand", "CaveJungle"),
    "biome_ruins_village": ("Residential", "Residential2", "Residential3"),
    "biome_ruins_military": ("Military", "MilitaryPits"),
    "biome_ruins_sacred": ("Sacred", "SacredAltar", "SacredDanger", "MoreAltars", "MuddySacred"),
    "biome_labyrinth": ("TheLabyrinth",),
    "biome_atrium": ("AtriumMaze",),
    "biome_blue_mushtree": ("BlueForest",),
    "biome_green_mushtree": ("GreenForest",),
    "biome_red_mushtree": ("RedForest",),
    "biome_lunar_grotto": ("MoonCaveForest",),
    "biome_archive": ("ArchiveMaze",),
    "biome_bat_cave": ("BigBatCave", "BatCloister"),
    "biome_rocky_spillagmite": ("RockyLand", "SpillagmiteCaverns", "CentipedeCaveTask"),
    "biome_sinkhole_forest": (
        "CaveExitTask1",
        "CaveExitTask2",
        "CaveExitTask3",
        "CaveExitTask4",
        "CaveExitTask5",
        "CaveExitTask6",
        "CaveExitTask7",
        "CaveExitTask8",
        "CaveExitTask9",
        "CaveExitTask10",
        "UndergroundForest",
        "PleasantSinkhole",
    ),
    "biome_cave_swamp_bunny": (
        "SwampySinkhole",
        "CaveSwamp",
        "RabbitTown",
        "RabbitCity",
        "SpiderLand",
        "RabbitSpiderWar",
        "FungalNoiseForest",
        "FungalNoiseMeadow",
        "ToadStoolTask1",
        "ToadStoolTask2",
        "ToadStoolTask3",
    ),
    # Derived directly from tile IDs during rasterization:
    "biome_land_passable": (),
}

CAVES_BIOMES: Tuple[str, ...] = tuple(CAVES_BIOME_TASKS.keys())

# Include both worldgen spawner prefabs (in 0000000002 saves) and live runtime prefabs
# so live client observations map to the exact same channels!
CAVES_POI_DEFS: Tuple[Tuple[str, Tuple[str, ...], float], ...] = (
    (
        "poi_lightbulb",
        (
            "flower_cave",
            "flower_cave_double",
            "flower_cave_triple",
            "flower_cave_withered",
            "flower_cave_double_withered",
            "flower_cave_triple_withered",
        ),
        1.0,
    ),
    ("poi_glowberry", ("wormlight_plant",), 1.5),
    (
        "poi_ancient_altar",
        ("ancient_altar", "ancient_altar_broken", "ancient_altar_spawner", "ancient_altar_broken_spawner"),
        3.5,
    ),
    ("poi_ancient_guardian", ("minotaur", "minotaur_spawner", "minotaurchest"), 4.0),
    ("poi_lichen", ("lichen",), 1.0),
    ("poi_cave_banana", ("cave_banana_tree",), 1.5),
    ("poi_cave_exit", ("cave_exit",), 3.0),
    ("poi_tentacle_pillar", ("tentacle_pillar", "tentacle_pillar_atrium"), 3.0),
    ("poi_monkeybarrel", ("monkeybarrel", "monkeybarrel_spawner"), 2.0),
    ("poi_dropperweb", ("dropperweb",), 2.0),
    ("poi_rabbithouse", ("rabbithouse",), 2.0),
    ("poi_spiderhole", ("spiderhole",), 1.5),
    ("poi_slurtlehole", ("slurtlehole",), 2.0),
    (
        "poi_stalagmite",
        ("stalagmite", "stalagmite_tall", "stalagmite_med", "stalagmite_low", "stalagmite_tall_med", "stalagmite_tall_low"),
        0.0,
    ),
    ("poi_mushtree", ("mushtree_tall", "mushtree_medium", "mushtree_small", "mushtree_moon"), 0.0),
    (
        "poi_ruins_clockworks",
        (
            "bishop_nightmare",
            "knight_nightmare",
            "rook_nightmare",
            "bishop_nightmare_spawner",
            "knight_nightmare_spawner",
            "rook_nightmare_spawner",
            "ruins_statue_head_spawner",
            "ruins_statue_head_nogem_spawner",
            "ruins_statue_mage_spawner",
            "ruins_statue_mage_nogem_spawner",
            "ruins_statue_head",
            "ruins_statue_mage",
        ),
        2.0,
    ),
    ("poi_nightmarelight", ("nightmarelight", "nightmarefissure"), 2.0),
    ("poi_toadstool", ("toadstool_cap",), 3.5),
    ("poi_archive_poi", ("archive_orchestrina_main", "archive_moon_statue", "archive_switch"), 3.0),
    ("poi_cave_resources", ("cave_fern", "reeds", "grass", "sapling", "berrybush", "berrybush2", "berrybush_juicy"), 0.0),
)

CAVES_POIS: Tuple[str, ...] = tuple(name for name, _, _ in CAVES_POI_DEFS)
CAVES_TARGETS: Tuple[str, ...] = CAVES_BIOMES + CAVES_POIS


@dataclass(frozen=True)
class ShardSpec:
    shard: str
    biomes: Tuple[str, ...]
    pois: Tuple[str, ...]
    targets: Tuple[str, ...]
    biome_tasks: Dict[str, Tuple[str, ...]]
    poi_defs: Tuple[Tuple[str, Tuple[str, ...], float], ...]
    prefab_to_poi_idx: Dict[str, int]
    task_to_biome_indices: Dict[str, Tuple[int, ...]]
    poi_sigmas: Tuple[float, ...]
    spawn_prefabs: Tuple[str, ...]


def _build_spec(
    shard: str,
    biome_tasks: Dict[str, Tuple[str, ...]],
    poi_defs: Tuple[Tuple[str, Tuple[str, ...], float], ...],
    spawn_prefabs: Tuple[str, ...],
) -> ShardSpec:
    biomes = tuple(biome_tasks.keys())
    pois = tuple(name for name, _, _ in poi_defs)
    prefab_to_poi: Dict[str, int] = {}
    for idx, (_, prefabs, _) in enumerate(poi_defs):
        for p in prefabs:
            prefab_to_poi[p] = idx
    task_to_biomes: Dict[str, List[int]] = {}
    for b_idx, (_, tasks) in enumerate(biome_tasks.items()):
        for t in tasks:
            task_to_biomes.setdefault(t, []).append(b_idx)
    return ShardSpec(
        shard=shard,
        biomes=biomes,
        pois=pois,
        targets=biomes + pois,
        biome_tasks=biome_tasks,
        poi_defs=poi_defs,
        prefab_to_poi_idx=prefab_to_poi,
        task_to_biome_indices={k: tuple(v) for k, v in task_to_biomes.items()},
        poi_sigmas=tuple(s for _, _, s in poi_defs),
        spawn_prefabs=spawn_prefabs,
    )


SURFACE_SPEC = _build_spec(
    "surface",
    SURFACE_BIOME_TASKS,
    SURFACE_POI_DEFS,
    ("multiplayer_portal", "spawnpoint_multiplayer", "spawnpoint_master"),
)

CAVES_SPEC = _build_spec(
    "caves",
    CAVES_BIOME_TASKS,
    CAVES_POI_DEFS,
    ("cave_exit",),
)


def get_shard_spec(shard: str) -> ShardSpec:
    s = shard.strip().lower()
    if s in ("surface", "master", "forest", "overworld"):
        return SURFACE_SPEC
    if s in ("caves", "cave"):
        return CAVES_SPEC
    raise ValueError(f"Unknown DST shard: {shard!r}")


# Human-friendly & dst-mcp resource/goal aliases -> canonical channel name
TARGET_ALIASES: Dict[str, Dict[str, str]] = {
    "surface": {
        "pig king": "poi_pigking",
        "pig_king": "poi_pigking",
        "pigking": "poi_pigking",
        "pig king biome": "biome_pig_king",
        "pig_king_biome": "biome_pig_king",
        "pig houses": "poi_pighouse",
        "pig house": "poi_pighouse",
        "pighouse": "poi_pighouse",
        "pigskin": "poi_pighouse",
        "pig torch": "poi_pigtorch",
        "pigtorch": "poi_pigtorch",
        "grass": "poi_grass",
        "cutgrass": "poi_grass",
        "gold": "poi_gold_rock",
        "goldnugget": "poi_gold_rock",
        "gold rock": "poi_gold_rock",
        "gold rocks": "poi_gold_rock",
        "rock2": "poi_gold_rock",
        "rocks": "poi_boulder_rock",
        "flint": "poi_boulder_rock",
        "nitre": "poi_boulder_rock",
        "twigs": "poi_twigs",
        "sapling": "poi_twigs",
        "twiggy": "poi_twigs",
        "berries": "poi_berrybush",
        "berry": "poi_berrybush",
        "reeds": "poi_reeds",
        "swamp": "biome_swamp",
        "marsh": "biome_swamp",
        "beefalo": "poi_beefalo",
        "savanna": "biome_savanna",
        "meat": "poi_beefalo",
        "spider": "poi_spiderden",
        "spiders": "poi_spiderden",
        "silk": "poi_spiderden",
        "tallbird": "poi_tallbirdnest",
        "bees": "poi_beehive",
        "walrus": "poi_walrus_camp",
        "mactusk": "poi_walrus_camp",
        "sinkhole": "poi_cave_entrance",
        "cave_entrance": "poi_cave_entrance",
        "wormhole": "poi_wormhole",
        "clockworks": "poi_clockworks",
        "gears": "poi_clockworks",
        "moonstone": "poi_moonbase",
        "moonbase": "poi_moonbase",
        "glommer": "poi_glommer",
        "dragonfly": "poi_dragonfly",
        "badlands": "biome_dragonfly_desert",
        "oasis": "poi_oasis",
        "cactus": "poi_cactus",
        "gravestone": "poi_gravestone",
        "touchstone": "poi_resurrectionstone",
        "resurrectionstone": "poi_resurrectionstone",
        "lunar island": "biome_lunar_island",
        "livinglog": "biome_forest",
        "forest": "biome_forest",
    },
    "caves": {
        "light bulbs": "poi_lightbulb",
        "light bulb": "poi_lightbulb",
        "lightbulbs": "poi_lightbulb",
        "lightbulb": "poi_lightbulb",
        "light bubls": "poi_lightbulb",
        "flower_cave": "poi_lightbulb",
        "mud": "biome_mud",
        "mud biome": "biome_mud",
        "mud_biome": "biome_mud",
        "glowberries": "poi_glowberry",
        "glowberry": "poi_glowberry",
        "wormlight": "poi_glowberry",
        "wormlight_plant": "poi_glowberry",
        "ruins": "biome_ruins_all",
        "the ruins": "biome_ruins_all",
        "ruins_all": "biome_ruins_all",
        "sacred": "biome_ruins_sacred",
        "labyrinth": "biome_labyrinth",
        "atrium": "biome_atrium",
        "ancient pseudo science station": "poi_ancient_altar",
        "ancient psuedo sciene station": "poi_ancient_altar",
        "ancient pseudoscience station": "poi_ancient_altar",
        "pseudoscience": "poi_ancient_altar",
        "ancient_altar": "poi_ancient_altar",
        "altar": "poi_ancient_altar",
        "ancient guardian": "poi_ancient_guardian",
        "the ancient guardian": "poi_ancient_guardian",
        "guardian": "poi_ancient_guardian",
        "minotaur": "poi_ancient_guardian",
        "lichen": "poi_lichen",
        "banana": "poi_cave_banana",
        "cave_banana": "poi_cave_banana",
        "stairs": "poi_cave_exit",
        "cave_exit": "poi_cave_exit",
        "tentacle": "poi_tentacle_pillar",
        "monkey": "poi_monkeybarrel",
        "monkeybarrel": "poi_monkeybarrel",
        "dropperweb": "poi_dropperweb",
        "bunnyman": "poi_rabbithouse",
        "rabbithouse": "poi_rabbithouse",
        "spiderhole": "poi_spiderhole",
        "slurtle": "poi_slurtlehole",
        "stalagmite": "poi_stalagmite",
        "mushtree": "poi_mushtree",
        "blue mushtree": "biome_blue_mushtree",
        "green mushtree": "biome_green_mushtree",
        "red mushtree": "biome_red_mushtree",
        "lunar grotto": "biome_lunar_grotto",
        "archive": "biome_archive",
        "toadstool": "poi_toadstool",
        "nightmare": "poi_nightmarelight",
        "clockworks": "poi_ruins_clockworks",
        "gears": "poi_ruins_clockworks",
    },
}


def resolve_target_alias(shard: str, query: str) -> Optional[str]:
    """Resolve a human/MCP target name or canonical channel name for a shard."""
    spec = get_shard_spec(shard)
    raw = query.strip().lower()
    if raw in spec.targets:
        return raw
    aliases = TARGET_ALIASES[spec.shard]
    if raw in aliases:
        return aliases[raw]
    normalized = raw.replace("-", " ").replace("_", " ").strip()
    if normalized in aliases:
        return aliases[normalized]
    # Substring fallback on canonical names
    compact = normalized.replace(" ", "_")
    for target in spec.targets:
        if target == compact or target.endswith("_" + compact):
            return target
    return None


def compute_taxonomy_hash() -> str:
    payload = {
        "format_version": FORMAT_VERSION,
        "pad_size": PAD_SIZE,
        "known_world_tiles": list(KNOWN_WORLD_TILES),
        # Ordered lists preserve exact biome channel index order under sort_keys=True
        "surface_biome_tasks": [[k, list(v)] for k, v in SURFACE_BIOME_TASKS.items()],
        "surface_pois": [[n, list(p), s] for n, p, s in SURFACE_POI_DEFS],
        "caves_biome_tasks": [[k, list(v)] for k, v in CAVES_BIOME_TASKS.items()],
        "caves_pois": [[n, list(p), s] for n, p, s in CAVES_POI_DEFS],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


TAXONOMY_HASH = compute_taxonomy_hash()
