"""MapUNet v3 taxonomy grounded in DST worldgen co-occurrence audits.

Strictly isolated from `map_model/taxonomy.py` (v2 `TAXONOMY_HASH = 3ad1b680272899b5`)
so v2 checkpoints, datasets, and runtime serving remain untouched while v3 is
trained and evaluated on unseen worlds.

Key v3 additions over v2:
  - Surface Biomes (22): splits Evergreen forests accurately into
    `biome_moonstone_forest` ("Forest hunters"), `biome_mandrake_forest`
    ("For a nice walk", previously misbucketed into `biome_deciduous_other`),
    `biome_pig_village` ("Befriend the pigs", w/ mini-swamp),
    `biome_triple_mactusk` ("The hunters", Savanna-bg, previously lumped into
    `biome_forest`), `biome_forest_all` (true evergreen union), room-level
    `biome_deep_forest` (`DeepForest`/`CrappyDeepForest`/`SpiderForest`), and
    tile-derived `biome_ocean_waterlogged` (tile 208).
  - Surface POIs (34): adds `poi_livingtree`, `poi_mandrake`, `poi_junkyard`
    (Scrappy Werepig `junk_pile_big`), `poi_terrarium` (`terrariumchest`),
    and Ocean POIs (`poi_crabking`, `poi_pearl`, `poi_moon_quay`, `poi_mangroves`).
    Frostjaw / ice island (`sharkboi`) is omitted from Day-1 worldgen targets
    because it spawns dynamically in Winter via `sharkboimanager` (0% at Day 1).
  - Caves Biomes (21): splits `ToadStoolTask1/3` (`biome_toadstool_mud`) and
    `ToadStoolTask2` (`biome_toadstool_cave`) out of `biome_cave_swamp_bunny`,
    and adds passable-connectivity `biome_labyrinth_approach` (captures both
    standard 4-column gateways and Run-3-style non-Entrance passable bridges
    while excluding impassable chasm rims).
  - Caves POIs (21): adds `poi_labyrinth_gateway` (passable gateway centroid,
    marked in `DERIVED_ONLY_POIS` so it is supervised on output ONLY and never
    leaked into live-impossible `witnessed_pois` input channels).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Tuple

from ..taxonomy import (
    IMPASSABLE_TILES,
    KNOWN_WORLD_TILES,
    NATIVE_SIZE,
    OCEAN_ALL_TILES,
    OCEAN_COASTAL_TILES,
    OCEAN_DEEP_TILES,
    PAD_SIZE,
    TILE_SIZE_WORLD,
    TILE_VOCAB_SIZE,
    WORLD_TILE_TO_VOCAB,
    is_tile_passable,
    pad_offset,
    tile_id_to_vocab,
    tile_to_world,
    world_to_tile,
)

FORMAT_VERSION_V3 = 3
OCEAN_WATERLOGGED_TILE = 208

# POIs derived purely from worldgen topology/connectivity (never emitted as
# prefabs by the live client) MUST be zeroed in input `witnessed_pois` during
# training/eval so there is zero train-to-live leakage!
DERIVED_ONLY_POIS: FrozenSet[str] = frozenset({"poi_labyrinth_gateway"})

# ---------------------------------------------------------------------------
# Overworld (surface) v3 Taxonomy: 22 Biomes + 34 POIs = 56 Targets
# ---------------------------------------------------------------------------
SURFACE_BIOME_TASKS_V3: Dict[str, Tuple[str, ...]] = {
    "biome_spawn_grassland": ("Make a pick",),
    "biome_pig_king": ("Speak to the king", "Speak to the king classic"),
    "biome_deciduous_other": ("Mole Colony Deciduous",),
    "biome_moonstone_forest": ("Forest hunters",),
    "biome_mandrake_forest": ("For a nice walk",),
    "biome_pig_village": ("Befriend the pigs",),
    "biome_triple_mactusk": ("The hunters",),
    "biome_forest_all": ("Forest hunters", "For a nice walk", "Befriend the pigs"),
    # Room-level derived dense forest (DeepForest / CrappyDeepForest / SpiderForest):
    "biome_deep_forest": (),
    "biome_rocky_gold": ("Dig that rock", "Mole Colony Rocks"),
    "biome_savanna": ("Great Plains",),
    "biome_swamp": ("Squeltch",),
    "biome_dragonfly_desert": ("Badlands",),
    "biome_oasis_desert": ("Lightning Bluff",),
    "biome_bees": ("Beeeees!", "Killer bees!", "Make a Beehat"),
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
    "biome_ocean_waterlogged": (),
    "biome_ocean_coastal": (),
    "biome_ocean_deep": (),
    "biome_land_passable": (),
}

# Room-name rules (matched against the final `:RoomName` segment of `topology.ids`)
SURFACE_BIOME_ROOMS_V3: Dict[str, Tuple[str, ...]] = {
    "biome_deep_forest": ("DeepForest", "CrappyDeepForest", "SpiderForest"),
}

SURFACE_BIOMES_V3: Tuple[str, ...] = tuple(SURFACE_BIOME_TASKS_V3.keys())

SURFACE_POI_DEFS_V3: Tuple[Tuple[str, Tuple[str, ...], float], ...] = (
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
    # --- v3 Surface Forest & Landmark POIs ---
    ("poi_livingtree", ("livingtree", "livingtree_halloween"), 3.0),
    ("poi_mandrake", ("mandrake_planted",), 2.5),
    ("poi_junkyard", ("junk_pile_big",), 3.5),
    ("poi_terrarium", ("terrariumchest",), 3.5),
    # --- v3 Exploratory Ocean POIs ---
    ("poi_crabking", ("crabking_spawner", "crabking"), 4.0),
    (
        "poi_pearl",
        (
            "hermithouse_construction1",
            "hermithouse_construction2",
            "hermithouse_construction3",
            "hermithouse",
            "hermitcrab",
        ),
        4.0,
    ),
    ("poi_moon_quay", ("monkeyqueen", "monkeyisland_portal"), 4.0),
    ("poi_mangroves", ("watertree_pillar",), 3.0),
)

SURFACE_POIS_V3: Tuple[str, ...] = tuple(name for name, _, _ in SURFACE_POI_DEFS_V3)
SURFACE_TARGETS_V3: Tuple[str, ...] = SURFACE_BIOMES_V3 + SURFACE_POIS_V3

OCEAN_EVAL_POIS_V3: Tuple[str, ...] = (
    "poi_crabking",
    "poi_pearl",
    "poi_moon_quay",
    "poi_mangroves",
)

# ---------------------------------------------------------------------------
# Caves v3 Taxonomy: 21 Biomes + 21 POIs = 42 Targets
# ---------------------------------------------------------------------------
CAVES_BIOME_TASKS_V3: Dict[str, Tuple[str, ...]] = {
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
    # Passable-connectivity derived approach funnel into TheLabyrinth (captures both
    # 4-column LabyrinthEntrance and Run-3-style non-Entrance passable bridges):
    "biome_labyrinth_approach": (),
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
    ),
    # Split Toadstool arenas cleanly out of biome_cave_swamp_bunny:
    "biome_toadstool_mud": ("ToadStoolTask1", "ToadStoolTask3"),
    "biome_toadstool_cave": ("ToadStoolTask2",),
    # Derived directly from tile IDs during rasterization:
    "biome_land_passable": (),
}

CAVES_BIOME_ROOMS_V3: Dict[str, Tuple[str, ...]] = {}

CAVES_BIOMES_V3: Tuple[str, ...] = tuple(CAVES_BIOME_TASKS_V3.keys())

CAVES_POI_DEFS_V3: Tuple[Tuple[str, Tuple[str, ...], float], ...] = (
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
    # Passable gateway tile(s) connecting outside caves/Ruins landmass to TheLabyrinth
    # (derived purely from passable connectivity; supervised on output ONLY, zeroed on input):
    ("poi_labyrinth_gateway", (), 3.5),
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

CAVES_POIS_V3: Tuple[str, ...] = tuple(name for name, _, _ in CAVES_POI_DEFS_V3)
CAVES_TARGETS_V3: Tuple[str, ...] = CAVES_BIOMES_V3 + CAVES_POIS_V3


@dataclass(frozen=True)
class ShardSpecV3:
    shard: str
    biomes: Tuple[str, ...]
    pois: Tuple[str, ...]
    targets: Tuple[str, ...]
    biome_tasks: Dict[str, Tuple[str, ...]]
    biome_rooms: Dict[str, Tuple[str, ...]]
    poi_defs: Tuple[Tuple[str, Tuple[str, ...], float], ...]
    prefab_to_poi_idx: Dict[str, int]
    task_to_biome_indices: Dict[str, Tuple[int, ...]]
    room_to_biome_indices: Dict[str, Tuple[int, ...]]
    poi_sigmas: Tuple[float, ...]
    derived_only_poi_indices: Tuple[int, ...]
    spawn_prefabs: Tuple[str, ...]


def _build_spec_v3(
    shard: str,
    biome_tasks: Dict[str, Tuple[str, ...]],
    biome_rooms: Dict[str, Tuple[str, ...]],
    poi_defs: Tuple[Tuple[str, Tuple[str, ...], float], ...],
    spawn_prefabs: Tuple[str, ...],
) -> ShardSpecV3:
    biomes = tuple(biome_tasks.keys())
    pois = tuple(name for name, _, _ in poi_defs)
    biome_name_to_idx = {name: i for i, name in enumerate(biomes)}

    prefab_to_poi: Dict[str, int] = {}
    derived_indices: List[int] = []
    for idx, (pname, prefabs, _) in enumerate(poi_defs):
        if pname in DERIVED_ONLY_POIS:
            derived_indices.append(idx)
        for p in prefabs:
            prefab_to_poi[p] = idx

    task_to_biomes: Dict[str, List[int]] = {}
    for b_idx, (_, tasks) in enumerate(biome_tasks.items()):
        for t in tasks:
            task_to_biomes.setdefault(t, []).append(b_idx)

    room_to_biomes: Dict[str, List[int]] = {}
    for b_name, rooms in biome_rooms.items():
        b_idx = biome_name_to_idx[b_name]
        for r in rooms:
            room_to_biomes.setdefault(r, []).append(b_idx)

    return ShardSpecV3(
        shard=shard,
        biomes=biomes,
        pois=pois,
        targets=biomes + pois,
        biome_tasks=biome_tasks,
        biome_rooms=biome_rooms,
        poi_defs=poi_defs,
        prefab_to_poi_idx=prefab_to_poi,
        task_to_biome_indices={k: tuple(v) for k, v in task_to_biomes.items()},
        room_to_biome_indices={k: tuple(v) for k, v in room_to_biomes.items()},
        poi_sigmas=tuple(s for _, _, s in poi_defs),
        derived_only_poi_indices=tuple(derived_indices),
        spawn_prefabs=spawn_prefabs,
    )


SURFACE_SPEC_V3 = _build_spec_v3(
    "surface",
    SURFACE_BIOME_TASKS_V3,
    SURFACE_BIOME_ROOMS_V3,
    SURFACE_POI_DEFS_V3,
    ("multiplayer_portal", "spawnpoint_multiplayer", "spawnpoint_master"),
)

CAVES_SPEC_V3 = _build_spec_v3(
    "caves",
    CAVES_BIOME_TASKS_V3,
    CAVES_BIOME_ROOMS_V3,
    CAVES_POI_DEFS_V3,
    ("cave_exit",),
)


def get_shard_spec_v3(shard: str) -> ShardSpecV3:
    s = shard.strip().lower()
    if s in ("surface", "master", "forest", "overworld"):
        return SURFACE_SPEC_V3
    if s in ("caves", "cave"):
        return CAVES_SPEC_V3
    raise ValueError(f"Unknown DST shard: {shard!r}")


TARGET_ALIASES_V3: Dict[str, Dict[str, str]] = {
    "surface": {
        "pig king": "poi_pigking",
        "pig_king": "poi_pigking",
        "pigking": "poi_pigking",
        "pig king biome": "biome_pig_king",
        "pig_king_biome": "biome_pig_king",
        "pig village": "biome_pig_village",
        "pig_village": "biome_pig_village",
        "pig village biome": "biome_pig_village",
        "pig village woods": "biome_pig_village",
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
        "boulder": "poi_boulder_rock",
        "boulder rock": "poi_boulder_rock",
        "twigs": "poi_twigs",
        "sapling": "poi_twigs",
        "twiggy": "poi_twigs",
        "twiggytree": "poi_twigs",
        "berries": "poi_berrybush",
        "berry": "poi_berrybush",
        "berrybush": "poi_berrybush",
        "reeds": "poi_reeds",
        "swamp": "biome_swamp",
        "marsh": "biome_swamp",
        "beefalo": "poi_beefalo",
        "savanna": "biome_savanna",
        "meat": "poi_beefalo",
        "spider": "poi_spiderden",
        "spiders": "poi_spiderden",
        "silk": "poi_spiderden",
        "spiderden": "poi_spiderden",
        "tallbird": "poi_tallbirdnest",
        "tallbirdnest": "poi_tallbirdnest",
        "bees": "poi_beehive",
        "beehive": "poi_beehive",
        "wasphive": "poi_beehive",
        "walrus": "poi_walrus_camp",
        "mactusk": "poi_walrus_camp",
        "walrus camp": "poi_walrus_camp",
        "sinkhole": "poi_cave_entrance",
        "cave_entrance": "poi_cave_entrance",
        "cave entrance": "poi_cave_entrance",
        "cave sinkhole": "poi_cave_entrance",
        "wormhole": "poi_wormhole",
        "wormholes": "poi_wormhole",
        "clockworks": "poi_clockworks",
        "gears": "poi_clockworks",
        "moonstone": "poi_moonbase",
        "moonbase": "poi_moonbase",
        "glommer": "poi_glommer",
        "statueglommer": "poi_glommer",
        "dragonfly": "poi_dragonfly",
        "dragonfly spawner": "poi_dragonfly",
        "badlands": "biome_dragonfly_desert",
        "dragonfly desert": "biome_dragonfly_desert",
        "oasis": "poi_oasis",
        "oasislake": "poi_oasis",
        "oasis desert": "biome_oasis_desert",
        "cactus": "poi_cactus",
        "cacti": "poi_cactus",
        "gravestone": "poi_gravestone",
        "mound": "poi_gravestone",
        "touchstone": "poi_resurrectionstone",
        "touch stone": "poi_resurrectionstone",
        "resurrectionstone": "poi_resurrectionstone",
        "rocky": "biome_rocky_gold",
        "rocky gold": "biome_rocky_gold",
        "rocky goldlands": "biome_rocky_gold",
        "mosaic": "biome_mosaic_meadow",
        "mosaic meadow": "biome_mosaic_meadow",
        "spider quarry": "biome_spider_quarry",
        "moonstone forest": "biome_moonstone_forest",
        "mandrake forest": "biome_mandrake_forest",
        "mandrake": "poi_mandrake",
        "mandrakes": "poi_mandrake",
        "mandrake_planted": "poi_mandrake",
        "mandrake planted": "poi_mandrake",
        "livingtree": "poi_livingtree",
        "living tree": "poi_livingtree",
        "livingtree halloween": "poi_livingtree",
        "livinglog": "poi_livingtree",
        "living log": "poi_livingtree",
        "deep forest": "biome_deep_forest",
        "forest": "biome_forest_all",
        "evergreen forest": "biome_forest_all",
        "triple mactusk": "biome_triple_mactusk",
        "triple walrus": "biome_triple_mactusk",
        "junkyard": "poi_junkyard",
        "scrappy werepig": "poi_junkyard",
        "junk_pile_big": "poi_junkyard",
        "junk pile big": "poi_junkyard",
        "junk pile": "poi_junkyard",
        "terrarium": "poi_terrarium",
        "terrariumchest": "poi_terrarium",
        "terrarium chest": "poi_terrarium",
        "lunar island": "biome_lunar_island",
        "moon island": "biome_lunar_island",
        "crab king": "poi_crabking",
        "crabking": "poi_crabking",
        "crabking spawner": "poi_crabking",
        "pearl": "poi_pearl",
        "hermit island": "poi_pearl",
        "hermitcrab": "poi_pearl",
        "hermithouse": "poi_pearl",
        "moon quay": "poi_moon_quay",
        "monkey island": "poi_moon_quay",
        "monkeyqueen": "poi_moon_quay",
        "mangroves": "poi_mangroves",
        "mangrove": "poi_mangroves",
        "watertree pillar": "poi_mangroves",
        "waterlogged": "biome_ocean_waterlogged",
        "ocean waterlogged": "biome_ocean_waterlogged",
    },
    "caves": {
        "light bulbs": "poi_lightbulb",
        "light bulb": "poi_lightbulb",
        "lightbulbs": "poi_lightbulb",
        "lightbulb": "poi_lightbulb",
        "light bubls": "poi_lightbulb",
        "flower_cave": "poi_lightbulb",
        "flower cave": "poi_lightbulb",
        "mud": "biome_mud",
        "mud biome": "biome_mud",
        "mud_biome": "biome_mud",
        "glowberries": "poi_glowberry",
        "glowberry": "poi_glowberry",
        "wormlight": "poi_glowberry",
        "wormlight_plant": "poi_glowberry",
        "wormlight plant": "poi_glowberry",
        "ruins": "biome_ruins_all",
        "the ruins": "biome_ruins_all",
        "ruins_all": "biome_ruins_all",
        "sacred": "biome_ruins_sacred",
        "ruins sacred": "biome_ruins_sacred",
        "sacred ruins": "biome_ruins_sacred",
        "military": "biome_ruins_military",
        "ruins military": "biome_ruins_military",
        "military ruins": "biome_ruins_military",
        "ruins wilds": "biome_ruins_wilds",
        "lichen land": "biome_ruins_wilds",
        "ruins village": "biome_ruins_village",
        "ruins residential": "biome_ruins_village",
        "monkey village": "biome_ruins_village",
        "labyrinth": "biome_labyrinth",
        "the labyrinth": "biome_labyrinth",
        "labyrinth approach": "biome_labyrinth_approach",
        "labyrinth entrance": "poi_labyrinth_gateway",
        "labyrinth gateway": "poi_labyrinth_gateway",
        "labyrinth bridge": "poi_labyrinth_gateway",
        "atrium": "biome_atrium",
        "ancient altar": "poi_ancient_altar",
        "ancient_altar": "poi_ancient_altar",
        "altar": "poi_ancient_altar",
        "pseudoscience": "poi_ancient_altar",
        "ancient pseudo science station": "poi_ancient_altar",
        "ancient psuedo sciene station": "poi_ancient_altar",
        "ancient pseudoscience station": "poi_ancient_altar",
        "ancient guardian": "poi_ancient_guardian",
        "the ancient guardian": "poi_ancient_guardian",
        "guardian": "poi_ancient_guardian",
        "minotaur": "poi_ancient_guardian",
        "lichen": "poi_lichen",
        "banana": "poi_cave_banana",
        "cave_banana": "poi_cave_banana",
        "cave banana": "poi_cave_banana",
        "cave banana tree": "poi_cave_banana",
        "stairs": "poi_cave_exit",
        "cave_exit": "poi_cave_exit",
        "cave exit": "poi_cave_exit",
        "tentacle": "poi_tentacle_pillar",
        "tentacle pillar": "poi_tentacle_pillar",
        "monkey": "poi_monkeybarrel",
        "monkeybarrel": "poi_monkeybarrel",
        "dropperweb": "poi_dropperweb",
        "bunnyman": "poi_rabbithouse",
        "rabbithouse": "poi_rabbithouse",
        "spiderhole": "poi_spiderhole",
        "slurtle": "poi_slurtlehole",
        "slurtlehole": "poi_slurtlehole",
        "stalagmite": "poi_stalagmite",
        "mushtree": "poi_mushtree",
        "blue mushtree": "biome_blue_mushtree",
        "blue mushroom": "biome_blue_mushtree",
        "blue cap": "biome_blue_mushtree",
        "blue forest": "biome_blue_mushtree",
        "green mushtree": "biome_green_mushtree",
        "green mushroom": "biome_green_mushtree",
        "red mushtree": "biome_red_mushtree",
        "red mushroom": "biome_red_mushtree",
        "lunar grotto": "biome_lunar_grotto",
        "archive": "biome_archive",
        "archive biome": "biome_archive",
        "archive poi": "poi_archive_poi",
        "orchestrina": "poi_archive_poi",
        "toadstool": "poi_toadstool",
        "toadstool cap": "poi_toadstool",
        "toadstool mud": "biome_toadstool_mud",
        "toadstool cave": "biome_toadstool_cave",
        "nightmare": "poi_nightmarelight",
        "nightmarelight": "poi_nightmarelight",
        "clockworks": "poi_ruins_clockworks",
        "ruins clockworks": "poi_ruins_clockworks",
        "gears": "poi_ruins_clockworks",
    },
}


def resolve_target_alias_v3(shard: str, query: str) -> Optional[str]:
    spec = get_shard_spec_v3(shard)
    raw = query.strip().lower()
    if raw in spec.targets:
        return raw
    aliases = TARGET_ALIASES_V3[spec.shard]
    if raw in aliases:
        return aliases[raw]
    normalized = raw.replace("-", " ").replace("_", " ").strip()
    if normalized in aliases:
        return aliases[normalized]
    compact = normalized.replace(" ", "_")
    for target in spec.targets:
        if target == compact or target.endswith("_" + compact):
            return target
    return None


def compute_taxonomy_hash_v3() -> str:
    payload = {
        "format_version": FORMAT_VERSION_V3,
        "pad_size": PAD_SIZE,
        "known_world_tiles": list(KNOWN_WORLD_TILES),
        "derived_only_pois": sorted(DERIVED_ONLY_POIS),
        "surface_biome_tasks": [[k, list(v)] for k, v in SURFACE_BIOME_TASKS_V3.items()],
        "surface_biome_rooms": [[k, list(v)] for k, v in SURFACE_BIOME_ROOMS_V3.items()],
        "surface_pois": [[n, list(p), s] for n, p, s in SURFACE_POI_DEFS_V3],
        "caves_biome_tasks": [[k, list(v)] for k, v in CAVES_BIOME_TASKS_V3.items()],
        "caves_biome_rooms": [[k, list(v)] for k, v in CAVES_BIOME_ROOMS_V3.items()],
        "caves_pois": [[n, list(p), s] for n, p, s in CAVES_POI_DEFS_V3],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


TAXONOMY_HASH_V3 = compute_taxonomy_hash_v3()
