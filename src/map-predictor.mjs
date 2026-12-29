/**
 * Client-side uncapped revealed-tile tracker and loopback HTTP client for the
 * 1:1 tile DST MapUNet inference server (`map_model/serve.py`, default port 8768).
 *
 * Strictly honors fog-of-war: tiles are recorded ONLY from `observation.map_samples`
 * and `observation.terrain` (already `CanSeePointOnMiniMap`-gated in `mod/modmain.lua`),
 * and witnessed POIs are recorded ONLY from client-observed structures/targets.
 * Gracefully returns `null` when the local prediction server is offline.
 */

const MAX_GRID_SIZE = 512;
const DEFAULT_ODD_GRID = 511; // exact tile alignment for odd DST maps (425, 453, 477)
const DEFAULT_EVEN_GRID = 512; // exact tile alignment for even DST maps (454, 512)
const TILE_SIZE = 4;
const DEFAULT_URL = 'http://127.0.0.1:8768';
const DEFAULT_TIMEOUT_MS = 2500;
const CACHE_TTL_MS = 15_000;
const DEFAULT_HTTP_RETRY_COOLDOWN_MS = 10_000;
const DEFAULT_MAX_TILE_DELTA = 6;
const DEFAULT_MAX_REVISION_DELTA = 24;
const DEFAULT_FRONTIER_MATCH_RADIUS = 6.0;

const validPoint = p => Number.isFinite(p?.x) && Number.isFinite(p?.z);

export function compassDir(origin, target) {
  if (!validPoint(origin) || !validPoint(target)) return null;
  const dx = target.x - origin.x;
  const dz = target.z - origin.z;
  if (Math.hypot(dx, dz) < 1.0) return 'HERE';
  const dirs = ['E', 'NE', 'N', 'NW', 'W', 'SW', 'S', 'SE'];
  const idx = ((Math.floor((Math.atan2(dz, dx) + Math.PI / 8) / (Math.PI / 4)) % 8) + 8) % 8;
  return dirs[idx];
}

export function branchIdForPoint(x, z, bucketWorld = 96) {
  if (!Number.isFinite(x) || !Number.isFinite(z)) return null;
  return `b:${Math.floor(x / bucketWorld)}:${Math.floor(z / bucketWorld)}`;
}

/**
 * Native DST world-to-tile conversion matching `GetTileCoordsAtPoint` for both
 * odd and even map sizes: tile `(tx, ty)` has world center `((tx - W/2)*4, (ty - H/2)*4)`.
 */
export function worldToTile(x, z, width = DEFAULT_ODD_GRID, height = DEFAULT_ODD_GRID) {
  return [
    Math.floor(x / TILE_SIZE + 0.5 + width / 2),
    Math.floor(z / TILE_SIZE + 0.5 + height / 2),
  ];
}

function detectGridSize(terrain) {
  const cx = terrain?.tile_center?.x;
  if (!Number.isFinite(cx)) return null;
  const mod = Math.abs(Math.round(cx)) % 4;
  return mod === 2 ? DEFAULT_ODD_GRID : DEFAULT_EVEN_GRID;
}

// Default dynamic `poi_watch` lists sent to the client Lua mod (`mod/modmain.lua`)
// per shard. Covers high-signal MapUNet v3 POIs and rare landmarks not already emitted
// unconditionally by the mod's static `structure_names` / `site_landmarks` tables.
export const DEFAULT_POI_WATCH = Object.freeze({
  surface: Object.freeze([
    'statueglommer',
    'moonbase',
    'oasislake',
    'dragonfly_spawner',
    'lava_pond',
    'walrus_camp',
    'beequeenhive',
    'chester_eyebone',
    'terrariumchest',
    'mandrake_planted',
    'junk_pile_big',
    'crabking_spawner',
    'hermithouse_construction1',
    'hermithouse',
    'monkeyqueen',
    'watertree_pillar',
    'pigtorch',
    'beehive',
    'wasphive',
    'mermhouse',
    'houndmound',
    'catcoonden',
    'reeds',
    'sapling_moon',
    'sculpture_rook',
    'sculpture_bishop',
    'sculpture_knight',
  ]),
  caves: Object.freeze([
    'tentacle_pillar',
    'tentacle_pillar_atrium',
    'toadstool_cap',
    'archive_orchestrina_main',
    'archive_moon_statue',
    'archive_switch',
    'ruins_statue_head',
    'ruins_statue_mage',
    'rabbithouse',
    'spiderhole',
    'slurtlehole',
    'mushtree_moon',
    'reeds',
  ]),
});

// Explicit shard-scoped MapUNet v3 `find_poi` taxonomy: exact witnessed prefabs & terrain
// completion criteria. Prefabs marked `requiresWatch: true` rely on dynamic
// `poi_watch` -> `observation.watched_pois` in mod adapter >= 0.19.68.
const FIND_POI_SPECS = {
  surface: {
    poi_pigking: { channel: 'poi_pigking', prefabs: ['pigking'], aliases: ['pig_king', 'pig king', 'pigking'] },
    biome_pig_king: { channel: 'biome_pig_king', prefabs: ['pigking', 'statueglommer'], aliases: ['pig_king_biome', 'pig king biome'] },
    biome_pig_village: { channel: 'biome_pig_village', prefabs: ['pighouse'], aliases: ['pig_village', 'pig village', 'pig_village_biome', 'pig village biome', 'pig village woods'] },
    poi_pighouse: { channel: 'poi_pighouse', prefabs: ['pighouse'], aliases: ['pighouse', 'pig_house', 'pig house', 'pig_houses', 'pig houses', 'pigskin'] },
    poi_pigtorch: { channel: 'poi_pigtorch', prefabs: ['pigtorch'], requiresWatch: true, aliases: ['pigtorch', 'pig_torch', 'pig torch'] },
    poi_grass: { channel: 'poi_grass', prefabs: ['grass'], aliases: ['grass', 'cutgrass'] },
    poi_gold_rock: { channel: 'poi_gold_rock', prefabs: ['rock2'], aliases: ['gold', 'goldnugget', 'gold_rock', 'gold_rocks', 'gold rock', 'gold rocks', 'rock2'] },
    poi_boulder_rock: { channel: 'poi_boulder_rock', prefabs: ['rock1', 'rock_flintless', 'rock_flintless_med', 'rock_moon'], aliases: ['rocks', 'flint', 'nitre', 'boulder', 'boulder rock'] },
    poi_twigs: { channel: 'poi_twigs', prefabs: ['sapling', 'sapling_moon', 'twiggytree'], aliases: ['twigs', 'sapling', 'twiggy', 'twiggytree'] },
    poi_berrybush: { channel: 'poi_berrybush', prefabs: ['berrybush', 'berrybush2', 'berrybush_juicy'], aliases: ['berries', 'berry', 'berrybush'] },
    poi_reeds: { channel: 'poi_reeds', prefabs: ['reeds'], requiresWatch: true, aliases: ['reeds'] },
    biome_swamp: { channel: 'biome_swamp', prefabs: ['reeds', 'mermhouse', 'merm'], terrainTypes: ['MARSH'], aliases: ['swamp', 'marsh'] },
    poi_beefalo: { channel: 'poi_beefalo', prefabs: ['beefalo'], aliases: ['beefalo', 'meat'] },
    biome_savanna: { channel: 'biome_savanna', prefabs: ['beefalo'], terrainTypes: ['SAVANNA'], aliases: ['savanna'] },
    poi_spiderden: { channel: 'poi_spiderden', prefabs: ['spiderden'], aliases: ['spider', 'spiders', 'silk', 'spiderden'] },
    poi_tallbirdnest: { channel: 'poi_tallbirdnest', prefabs: ['tallbirdnest'], aliases: ['tallbird', 'tallbirdnest'] },
    poi_beehive: { channel: 'poi_beehive', prefabs: ['beehive', 'wasphive'], requiresWatch: true, aliases: ['bees', 'beehive', 'wasphive'] },
    poi_walrus_camp: { channel: 'poi_walrus_camp', prefabs: ['walrus_camp'], requiresWatch: true, aliases: ['walrus', 'mactusk', 'walrus_camp', 'walrus camp'] },
    poi_cave_entrance: { channel: 'poi_cave_entrance', prefabs: ['cave_entrance', 'cave_entrance_open'], aliases: ['sinkhole', 'cave_entrance', 'cave entrance', 'cave sinkhole'] },
    poi_wormhole: { channel: 'poi_wormhole', prefabs: ['wormhole'], aliases: ['wormhole', 'wormholes'] },
    poi_clockworks: { channel: 'poi_clockworks', prefabs: ['bishop', 'knight', 'rook', 'sculpture_rook', 'sculpture_bishop', 'sculpture_knight'], aliases: ['clockworks', 'gears'] },
    poi_moonbase: { channel: 'poi_moonbase', prefabs: ['moonbase'], requiresWatch: true, aliases: ['moonstone', 'moonbase'] },
    poi_glommer: { channel: 'poi_glommer', prefabs: ['statueglommer'], requiresWatch: true, aliases: ['glommer', 'statueglommer'] },
    poi_dragonfly: { channel: 'poi_dragonfly', prefabs: ['dragonfly_spawner', 'lava_pond'], requiresWatch: true, aliases: ['dragonfly', 'dragonfly_spawner'] },
    poi_oasis: { channel: 'poi_oasis', prefabs: ['oasislake'], requiresWatch: true, aliases: ['oasis', 'oasislake'] },
    poi_cactus: { channel: 'poi_cactus', prefabs: ['cactus', 'oasis_cactus'], aliases: ['cactus', 'cacti'] },
    poi_gravestone: { channel: 'poi_gravestone', prefabs: ['gravestone', 'mound'], aliases: ['gravestone', 'mound'] },
    poi_resurrectionstone: { channel: 'poi_resurrectionstone', prefabs: ['resurrectionstone'], aliases: ['touchstone', 'touch stone', 'resurrectionstone'] },
    poi_livingtree: { channel: 'poi_livingtree', prefabs: ['livingtree', 'livingtree_halloween'], aliases: ['livingtree', 'living_tree', 'living tree', 'livinglog', 'living_log', 'living log', 'livingtree_halloween'] },
    poi_mandrake: { channel: 'poi_mandrake', prefabs: ['mandrake_planted'], requiresWatch: true, aliases: ['mandrake', 'mandrakes', 'mandrake_planted', 'mandrake planted'] },
    poi_junkyard: { channel: 'poi_junkyard', prefabs: ['junk_pile_big'], requiresWatch: true, aliases: ['junkyard', 'scrappy_werepig', 'scrappy werepig', 'junk_pile_big', 'junk pile'] },
    poi_terrarium: { channel: 'poi_terrarium', prefabs: ['terrariumchest'], requiresWatch: true, aliases: ['terrarium', 'terrariumchest', 'terrarium chest'] },
    poi_crabking: { channel: 'poi_crabking', prefabs: ['crabking_spawner', 'crabking'], requiresWatch: true, aliases: ['crabking', 'crab_king', 'crab king', 'crabking_spawner'] },
    poi_pearl: { channel: 'poi_pearl', prefabs: ['hermithouse_construction1', 'hermithouse_construction2', 'hermithouse_construction3', 'hermithouse', 'hermitcrab'], requiresWatch: true, aliases: ['pearl', 'hermit_island', 'hermit island', 'hermitcrab', 'hermithouse'] },
    poi_moon_quay: { channel: 'poi_moon_quay', prefabs: ['monkeyqueen', 'monkeyisland_portal'], requiresWatch: true, aliases: ['moon_quay', 'moon quay', 'monkey_island', 'monkey island', 'monkeyqueen'] },
    poi_mangroves: { channel: 'poi_mangroves', prefabs: ['watertree_pillar'], requiresWatch: true, aliases: ['mangroves', 'mangrove', 'watertree_pillar'] },
    biome_forest_all: { channel: 'biome_forest_all', prefabs: [], terrainTypes: ['FOREST'], aliases: ['forest', 'evergreen_forest', 'evergreen forest', 'forest_all'] },
    biome_moonstone_forest: { channel: 'biome_moonstone_forest', prefabs: ['moonbase'], requiresWatch: true, aliases: ['moonstone_forest', 'moonstone forest'] },
    biome_mandrake_forest: { channel: 'biome_mandrake_forest', prefabs: ['mandrake_planted'], requiresWatch: true, aliases: ['mandrake_forest', 'mandrake forest'] },
    biome_deep_forest: { channel: 'biome_deep_forest', prefabs: [], terrainTypes: ['FOREST'], aliases: ['deep_forest', 'deep forest'] },
    biome_triple_mactusk: { channel: 'biome_triple_mactusk', prefabs: ['walrus_camp'], requiresWatch: true, aliases: ['triple_mactusk', 'triple mactusk', 'triple_walrus', 'triple walrus'] },
    biome_ocean_waterlogged: { channel: 'biome_ocean_waterlogged', prefabs: ['watertree_pillar'], requiresWatch: true, aliases: ['waterlogged', 'ocean_waterlogged', 'ocean waterlogged'] },
  },
  caves: {
    poi_lightbulb: { channel: 'poi_lightbulb', prefabs: ['flower_cave', 'flower_cave_double', 'flower_cave_triple'], aliases: ['light_bulbs', 'light bulbs', 'light_bulb', 'light bulb', 'lightbulb', 'lightbulbs', 'light bubls', 'flower_cave'] },
    biome_mud: { channel: 'biome_mud', prefabs: [], terrainTypes: ['MUD'], aliases: ['mud', 'mud_biome', 'mud biome'] },
    poi_glowberry: { channel: 'poi_glowberry', prefabs: ['wormlight_plant'], aliases: ['glowberries', 'glowberry', 'wormlight', 'wormlight_plant'] },
    biome_ruins_all: { channel: 'biome_ruins_all', prefabs: ['ancient_altar', 'ancient_altar_broken', 'nightmarelight'], terrainTypes: ['TILES', 'TILES_GLOW', 'TRIM', 'TRIM_GLOW', 'BRICK', 'BRICK_GLOW'], aliases: ['ruins', 'the_ruins', 'the ruins'] },
    biome_ruins_sacred: { channel: 'biome_ruins_sacred', prefabs: ['ancient_altar', 'ancient_altar_broken'], aliases: ['ruins_sacred', 'ruins sacred', 'sacred', 'sacred_ruins', 'sacred ruins'] },
    biome_ruins_military: { channel: 'biome_ruins_military', prefabs: ['rook_nightmare', 'bishop_nightmare', 'knight_nightmare'], aliases: ['ruins_military', 'ruins military', 'military', 'military_ruins', 'military ruins'] },
    biome_ruins_wilds: { channel: 'biome_ruins_wilds', prefabs: ['lichen', 'cave_banana_tree'], aliases: ['ruins_wilds', 'ruins wilds', 'wilds', 'lichen_land', 'lichen land'] },
    biome_ruins_village: { channel: 'biome_ruins_village', prefabs: ['monkeybarrel'], aliases: ['ruins_village', 'ruins village', 'ruins_residential', 'ruins residential', 'monkey_village', 'monkey village'] },
    biome_blue_mushtree: { channel: 'biome_blue_mushtree', prefabs: ['mushtree_tall'], aliases: ['blue_mushtree', 'blue mushtree', 'blue_mushroom', 'blue mushroom', 'blue_forest', 'blue forest', 'blue_cap', 'blue cap'] },
    biome_labyrinth: { channel: 'biome_labyrinth', prefabs: ['minotaur', 'minotaurchest'], confirmedLabyrinth: true, aliases: ['labyrinth', 'the_labyrinth', 'the labyrinth'] },
    biome_labyrinth_approach: { channel: 'biome_labyrinth_approach', prefabs: ['minotaur', 'minotaurchest'], confirmedLabyrinth: true, aliases: ['labyrinth_approach', 'labyrinth approach'] },
    poi_labyrinth_gateway: { channel: 'poi_labyrinth_gateway', prefabs: [], confirmedLabyrinth: true, aliases: ['labyrinth_gateway', 'labyrinth gateway', 'labyrinth_entrance', 'labyrinth entrance', 'labyrinth_bridge', 'labyrinth bridge'] },
    poi_ancient_altar: { channel: 'poi_ancient_altar', prefabs: ['ancient_altar', 'ancient_altar_broken'], aliases: ['ancient_altar', 'ancient altar', 'altar', 'pseudoscience', 'ancient_pseudo_science_station', 'ancient pseudo science station', 'ancient_pseudoscience_station', 'ancient pseudoscience station', 'ancient psuedo sciene station'] },
    poi_ancient_guardian: { channel: 'poi_ancient_guardian', prefabs: ['minotaur', 'minotaurchest'], aliases: ['ancient_guardian', 'ancient guardian', 'the_ancient_guardian', 'the ancient guardian', 'guardian', 'minotaur'] },
    poi_lichen: { channel: 'poi_lichen', prefabs: ['lichen'], aliases: ['lichen'] },
    poi_cave_banana: { channel: 'poi_cave_banana', prefabs: ['cave_banana_tree'], aliases: ['banana', 'cave_banana', 'cave banana', 'cave_banana_tree'] },
    poi_cave_exit: { channel: 'poi_cave_exit', prefabs: ['cave_exit'], aliases: ['stairs', 'cave_exit', 'cave exit', 'cave stairs'] },
    poi_tentacle_pillar: { channel: 'poi_tentacle_pillar', prefabs: ['tentacle_pillar', 'tentacle_pillar_atrium'], requiresWatch: true, aliases: ['tentacle', 'tentacle_pillar', 'tentacle pillar'] },
    poi_monkeybarrel: { channel: 'poi_monkeybarrel', prefabs: ['monkeybarrel'], aliases: ['monkey', 'monkeybarrel'] },
    poi_dropperweb: { channel: 'poi_dropperweb', prefabs: ['dropperweb'], aliases: ['dropperweb'] },
    poi_rabbithouse: { channel: 'poi_rabbithouse', prefabs: ['rabbithouse'], requiresWatch: true, aliases: ['bunnyman', 'rabbithouse'] },
    poi_spiderhole: { channel: 'poi_spiderhole', prefabs: ['spiderhole'], requiresWatch: true, aliases: ['spiderhole'] },
    poi_slurtlehole: { channel: 'poi_slurtlehole', prefabs: ['slurtlehole'], requiresWatch: true, aliases: ['slurtle', 'slurtlehole'] },
    poi_stalagmite: { channel: 'poi_stalagmite', prefabs: ['stalagmite', 'stalagmite_tall', 'stalagmite_med', 'stalagmite_low'], aliases: ['stalagmite', 'goldnugget', 'rocks', 'flint'] },
    poi_mushtree: { channel: 'poi_mushtree', prefabs: ['mushtree_tall', 'mushtree_medium', 'mushtree_small', 'mushtree_moon'], aliases: ['mushtree'] },
    poi_ruins_clockworks: { channel: 'poi_ruins_clockworks', prefabs: ['bishop_nightmare', 'knight_nightmare', 'rook_nightmare', 'ruins_statue_head', 'ruins_statue_mage'], aliases: ['clockworks', 'ruins clockworks', 'gears'] },
    poi_nightmarelight: { channel: 'poi_nightmarelight', prefabs: ['nightmarelight', 'nightmarefissure'], aliases: ['nightmare', 'nightmarelight'] },
    poi_toadstool: { channel: 'poi_toadstool', prefabs: ['toadstool_cap'], requiresWatch: true, aliases: ['toadstool', 'toadstool_cap', 'toadstool cap'] },
    biome_toadstool_mud: { channel: 'biome_toadstool_mud', prefabs: ['toadstool_cap'], requiresWatch: true, aliases: ['toadstool_mud', 'toadstool mud'] },
    biome_toadstool_cave: { channel: 'biome_toadstool_cave', prefabs: ['toadstool_cap'], requiresWatch: true, aliases: ['toadstool_cave', 'toadstool cave'] },
    poi_archive_poi: { channel: 'poi_archive_poi', prefabs: ['archive_orchestrina_main', 'archive_moon_statue', 'archive_switch'], requiresWatch: true, aliases: ['archive', 'archive_poi', 'archive poi', 'orchestrina'] },
  },
};

export const TARGET_ALIASES = Object.freeze({
  surface: Object.freeze({
    ...Object.fromEntries(Object.values(FIND_POI_SPECS.surface).flatMap(s => [
      [s.channel, s.channel],
      ...s.aliases.map(a => [a, s.channel]),
    ])),
    biome_spawn_grassland: 'biome_spawn_grassland',
    biome_deciduous_other: 'biome_deciduous_other',
    biome_rocky_gold: 'biome_rocky_gold',
    rocky: 'biome_rocky_gold',
    'rocky gold': 'biome_rocky_gold',
    biome_dragonfly_desert: 'biome_dragonfly_desert',
    badlands: 'biome_dragonfly_desert',
    'dragonfly desert': 'biome_dragonfly_desert',
    biome_oasis_desert: 'biome_oasis_desert',
    'oasis desert': 'biome_oasis_desert',
    biome_bees: 'biome_bees',
    biome_spider_quarry: 'biome_spider_quarry',
    'spider quarry': 'biome_spider_quarry',
    biome_mosaic_meadow: 'biome_mosaic_meadow',
    mosaic: 'biome_mosaic_meadow',
    'mosaic meadow': 'biome_mosaic_meadow',
    biome_lunar_island: 'biome_lunar_island',
    'lunar island': 'biome_lunar_island',
    lunar_island: 'biome_lunar_island',
    'moon island': 'biome_lunar_island',
    biome_ocean_coastal: 'biome_ocean_coastal',
    biome_ocean_deep: 'biome_ocean_deep',
    biome_land_passable: 'biome_land_passable',
    poi_trees_evergreen: 'poi_trees_evergreen',
    poi_trees_deciduous: 'poi_trees_deciduous',
  }),
  caves: Object.freeze({
    ...Object.fromEntries(Object.values(FIND_POI_SPECS.caves).flatMap(s => [
      [s.channel, s.channel],
      ...s.aliases.map(a => [a, s.channel]),
    ])),
    atrium: 'biome_atrium',
    biome_atrium: 'biome_atrium',
    biome_green_mushtree: 'biome_green_mushtree',
    green_mushtree: 'biome_green_mushtree',
    'green mushtree': 'biome_green_mushtree',
    biome_red_mushtree: 'biome_red_mushtree',
    red_mushtree: 'biome_red_mushtree',
    'red mushtree': 'biome_red_mushtree',
    biome_lunar_grotto: 'biome_lunar_grotto',
    lunar_grotto: 'biome_lunar_grotto',
    'lunar grotto': 'biome_lunar_grotto',
    biome_archive: 'biome_archive',
    'archive biome': 'biome_archive',
    biome_bat_cave: 'biome_bat_cave',
    biome_rocky_spillagmite: 'biome_rocky_spillagmite',
    biome_sinkhole_forest: 'biome_sinkhole_forest',
    biome_cave_swamp_bunny: 'biome_cave_swamp_bunny',
    biome_land_passable: 'biome_land_passable',
    poi_cave_resources: 'poi_cave_resources',
  }),
});

export function resolveTargetChannel(shard, query) {
  if (!shard || !Object.hasOwn(TARGET_ALIASES, shard) || typeof query !== 'string') return null;
  const raw = query.trim().toLowerCase();
  if (!raw) return null;
  const map = TARGET_ALIASES[shard];
  if (Object.hasOwn(map, raw)) return map[raw];
  const normSpace = raw.replace(/[-_]+/g, ' ').trim();
  if (Object.hasOwn(map, normSpace)) return map[normSpace];
  const normUnder = normSpace.replace(/\s+/g, '_');
  if (Object.hasOwn(map, normUnder)) return map[normUnder];
  return null;
}

export function resolveFindPoiSpec(shard, query, watchedPrefabs = null, explicitCustomPrefabs = null) {
  if (!shard || !Object.hasOwn(FIND_POI_SPECS, shard) || typeof query !== 'string') return null;
  const raw = query.trim().toLowerCase();
  if (!raw) return null;
  const specs = FIND_POI_SPECS[shard];
  // If the user explicitly watched a concrete prefab ID (e.g. "meat"), honor the exact
  // prefab unless an existing spec already owns that exact prefab in its prefabs list.
  if (Array.isArray(explicitCustomPrefabs) && /^[a-z0-9_]{1,128}$/.test(raw) && explicitCustomPrefabs.includes(raw)) {
    const ownedSpec = Object.values(specs).find(s => s.channel?.startsWith('poi_') && s.prefabs?.includes(raw));
    if (ownedSpec) return ownedSpec;
    return { channel: null, prefabs: [raw], requiresWatch: true, customPrefab: true };
  }
  if (Object.hasOwn(specs, raw)) return specs[raw];
  const normSpace = raw.replace(/[-_]+/g, ' ').trim();
  const normUnder = normSpace.replace(/\s+/g, '_');
  for (const spec of Object.values(specs)) {
    if (spec.channel === normUnder) return spec;
    if (spec.aliases.includes(raw) || spec.aliases.includes(normSpace) || spec.aliases.includes(normUnder)) {
      return spec;
    }
  }
  // Support arbitrary dynamically watched prefabs (e.g. chester_eyebone, terrariumchest)
  if (Array.isArray(watchedPrefabs) && /^[a-z0-9_]{1,128}$/.test(raw) && watchedPrefabs.includes(raw)) {
    return { channel: null, prefabs: [raw], requiresWatch: true, customPrefab: true };
  }
  return null;
}

export function targetForGoal(shard, goal, fallbackNeed, explicitCustomPrefabs = null) {
  if (!shard || !['surface', 'caves'].includes(shard)) return null;
  if (goal?.type === 'find_poi' && typeof goal.target === 'string') {
    const spec = resolveFindPoiSpec(shard, goal.target, null, explicitCustomPrefabs);
    return spec?.channel ? { target: spec.channel, need: goal.target.trim() } : null;
  }
  if (goal?.type === 'scout' && typeof goal.prefab === 'string') {
    const spec = resolveFindPoiSpec(shard, goal.prefab);
    return spec ? { target: spec.channel, need: goal.prefab } : null;
  }
  if (goal?.type === 'gather' && typeof goal.product === 'string') {
    const spec = resolveFindPoiSpec(shard, goal.product);
    return spec ? { target: spec.channel, need: goal.product } : null;
  }
  if (goal?.type === 'hunt' && shard === 'surface') {
    return { target: 'poi_beefalo', need: 'meat' };
  }
  if (typeof fallbackNeed === 'string') {
    const spec = resolveFindPoiSpec(shard, fallbackNeed);
    return spec ? { target: spec.channel, need: fallbackNeed } : null;
  }
  return null;
}

/** Uncapped per-world revealed tile & witnessed POI cache (client-visible only). */
export class RevealedTileMap {
  constructor() {
    this.worlds = new Map();
  }

  _world(worldKey) {
    let w = this.worlds.get(worldKey);
    if (!w) {
      w = { gridSize: DEFAULT_ODD_GRID, parityLocked: false, revision: 0, tiles: new Map(), pois: new Map(), pendingTiles: new Map(), pendingPois: new Map() };
      this.worlds.set(worldKey, w);
      while (this.worlds.size > 8) this.worlds.delete(this.worlds.keys().next().value);
    }
    return w;
  }

  _flushPending(w) {
    const gs = w.gridSize;
    for (const rec of w.pendingTiles.values()) {
      const [tx, ty] = worldToTile(rec.x, rec.z, gs, gs);
      if (tx < 0 || tx >= gs || ty < 0 || ty >= gs) continue;
      w.tiles.set(`${tx}:${ty}`, { ...rec, tx, ty });
    }
    for (const rec of w.pendingPois.values()) {
      const [tx, ty] = worldToTile(rec.x, rec.z, gs, gs);
      if (tx < 0 || tx >= gs || ty < 0 || ty >= gs) continue;
      w.pois.set(`${rec.prefab}:${tx}:${ty}`, { ...rec, tx, ty });
    }
    w.pendingTiles.clear();
    w.pendingPois.clear();
    w.revision += 1;
  }

  observe(worldKey, observation, navigation) {
    if (!worldKey || !observation || observation.lifecycle !== 'in_game' || observation.observation_failed) return;
    const w = this._world(worldKey);
    const detected = detectGridSize(observation.terrain);
    if (detected && !w.parityLocked) {
      w.gridSize = detected;
      w.parityLocked = true;
      if (w.pendingTiles.size || w.pendingPois.size) this._flushPending(w);
    }
    const gs = w.gridSize;
    let changed = false;

    const addSample = sample => {
      if (!validPoint(sample)) return;
      const tile = Number.isInteger(sample.tile) ? sample.tile : 0;
      const passable = typeof sample.passable === 'boolean' ? (sample.passable ? 1 : 0) : null;
      const road = sample.road === true ? 1 : 0;
      if (!w.parityLocked) {
        const rawKey = `${sample.x}:${sample.z}`;
        const prev = w.pendingTiles.get(rawKey);
        // Always refresh insertion order so A->B->A preserves latest recency on flush/export
        w.pendingTiles.delete(rawKey);
        w.pendingTiles.set(rawKey, { x: sample.x, z: sample.z, tile, passable, road });
        if (!prev || prev.tile !== tile || prev.passable !== passable || prev.road !== road) {
          changed = true;
        }
        return;
      }
      const [tx, ty] = worldToTile(sample.x, sample.z, gs, gs);
      if (tx < 0 || tx >= gs || ty < 0 || ty >= gs) return;
      const key = `${tx}:${ty}`;
      const prev = w.tiles.get(key);
      if (!prev || prev.tile !== tile || prev.passable !== passable || prev.road !== road) {
        w.tiles.set(key, { x: sample.x, z: sample.z, tx, ty, tile, passable, road });
        changed = true;
      }
    };
    if (Array.isArray(observation.map_samples)) observation.map_samples.forEach(addSample);
    if (observation.terrain) addSample(observation.terrain);
    if (Array.isArray(navigation?.coverage) && w.tiles.size === 0 && w.pendingTiles.size === 0) {
      navigation.coverage.forEach(addSample);
    }

    const addPoi = item => {
      if (!validPoint(item) || typeof item.prefab !== 'string' || !item.prefab) return;
      if (!w.parityLocked) {
        const rawKey = `${item.prefab}:${item.x}:${item.z}`;
        if (!w.pendingPois.has(rawKey)) {
          w.pendingPois.set(rawKey, { x: item.x, z: item.z, prefab: item.prefab });
          changed = true;
        }
        return;
      }
      const [tx, ty] = worldToTile(item.x, item.z, gs, gs);
      if (tx < 0 || tx >= gs || ty < 0 || ty >= gs) return;
      const key = `${item.prefab}:${tx}:${ty}`;
      if (!w.pois.has(key)) {
        w.pois.set(key, { x: item.x, z: item.z, tx, ty, prefab: item.prefab });
        changed = true;
      }
    };
    if (Array.isArray(observation.structures)) observation.structures.forEach(addPoi);
    if (Array.isArray(observation.targets)) observation.targets.forEach(addPoi);
    if (Array.isArray(observation.watched_pois)) observation.watched_pois.forEach(addPoi);
    if (Array.isArray(navigation?.structures)) navigation.structures.forEach(addPoi);
    if (Array.isArray(navigation?.resources)) navigation.resources.forEach(addPoi);
    if (changed) w.revision += 1;
  }

  exportForWorld(worldKey) {
    const w = this.worlds.get(worldKey);
    if (!w) return { width: DEFAULT_ODD_GRID, height: DEFAULT_ODD_GRID, revealed_tiles: [], witnessed_pois: [] };
    const gs = Math.min(w.gridSize, MAX_GRID_SIZE);
    if (!w.parityLocked && (w.pendingTiles.size || w.pendingPois.size)) {
      const tiles = new Map();
      for (const rec of w.pendingTiles.values()) {
        const [tx, ty] = worldToTile(rec.x, rec.z, gs, gs);
        if (tx >= 0 && tx < gs && ty >= 0 && ty < gs) tiles.set(`${tx}:${ty}`, [tx, ty, rec.tile, rec.passable, rec.road]);
      }
      const pois = new Map();
      for (const rec of w.pendingPois.values()) {
        const [tx, ty] = worldToTile(rec.x, rec.z, gs, gs);
        if (tx >= 0 && tx < gs && ty >= 0 && ty < gs) pois.set(`${rec.prefab}:${tx}:${ty}`, [tx, ty, rec.prefab]);
      }
      return { width: gs, height: gs, revealed_tiles: [...tiles.values()], witnessed_pois: [...pois.values()] };
    }
    return {
      width: gs,
      height: gs,
      revealed_tiles: [...w.tiles.values()].map(r => [r.tx, r.ty, r.tile, r.passable, r.road]),
      witnessed_pois: [...w.pois.values()].map(r => [r.tx, r.ty, r.prefab]),
    };
  }

  size(worldKey) {
    const w = this.worlds.get(worldKey);
    return w ? (w.parityLocked ? w.tiles.size : w.pendingTiles.size) : 0;
  }

  revision(worldKey) {
    return this.worlds.get(worldKey)?.revision ?? 0;
  }

  gridSize(worldKey) {
    return this.worlds.get(worldKey)?.gridSize ?? DEFAULT_ODD_GRID;
  }
}

/**
 * Compute an additive frontier score bonus in [0, 56] from a MapUNet prediction
 * entry (`{ ranked_frontiers: [...] }`) for a candidate frontier `(x, z)`.
 */
export function lookupFrontierBonus(prediction, candidate) {
  const ranked = prediction?.ranked_frontiers;
  if (!Array.isArray(ranked) || !ranked.length || !validPoint(candidate)) return 0;
  let match = null;
  let bestDist = 6.0;
  for (const entry of ranked) {
    const d = Math.hypot(entry.x - candidate.x, entry.z - candidate.z);
    if (d < bestDist) {
      bestDist = d;
      match = entry;
    }
  }
  if (!match) return 0;
  const maxScore = ranked[0]?.score ?? 0;
  if (!(maxScore > 0)) return 0;
  const relative = Math.max(0, Math.min(1, match.score / maxScore));
  const confidence = Math.max(0.25, Math.min(1, (prediction.max_fog_prob ?? 0.5) * 1.5));
  return 56 * relative * confidence;
}

function frontierFingerprint(frontiers) {
  if (!Array.isArray(frontiers) || !frontiers.length) return '0';
  return frontiers
    .slice(0, 512)
    .map(f => {
      const hx = Number.isFinite(f.heading_x) ? String(f.heading_x) : '';
      const hz = Number.isFinite(f.heading_z) ? String(f.heading_z) : '';
      return `${f.x},${f.z},${hx},${hz}`;
    })
    .join(';');
}

function normalizeBranches(branches) {
  if (!Array.isArray(branches) || !branches.length) return [];
  const out = [];
  for (const entry of branches) {
    if (!entry || typeof entry !== 'object') continue;
    const hasId = typeof entry.branch_id === 'string' && entry.branch_id.trim().length > 0;
    const hasXy = validPoint(entry);
    if (!hasId && !hasXy) continue;
    const visits = Number.isFinite(entry.visits) && entry.visits >= 0 ? entry.visits : 1;
    out.push({
      ...(hasXy ? { x: entry.x, z: entry.z } : {}),
      ...(hasId ? { branch_id: entry.branch_id.trim() } : {}),
      visits,
      ...(Number.isFinite(entry.radius) && entry.radius > 0 ? { radius: entry.radius } : {}),
      ...(entry.exhausted === true ? { exhausted: true } : {}),
    });
    if (out.length >= 256) break;
  }
  return out;
}

function summarizePrediction(worldKey, shard, player, result, at) {
  const preds = result?.predictions;
  if (!preds || typeof preds !== 'object') return null;
  const targets = {};
  for (const [label, pred] of Object.entries(preds)) {
    if (!pred || typeof pred !== 'object') continue;
    const sourceFrontiers = Array.isArray(pred.alternative_frontiers) && pred.alternative_frontiers.length
      ? pred.alternative_frontiers
      : (Array.isArray(pred.ranked_frontiers) ? pred.ranked_frontiers : []);
    const peak = pred.peaks?.[0];
    targets[label] = {
      channel: pred.channel ?? label,
      kind: pred.kind ?? null,
      max_fog_prob: pred.max_fog_prob ?? null,
      top_peak: peak && validPoint(peak)
        ? {
            x: peak.x,
            z: peak.z,
            prob: peak.probability ?? peak.prob ?? null,
            dir: compassDir(player, peak),
            dist: validPoint(player) ? Math.round(Math.hypot(peak.x - player.x, peak.z - player.z) * 10) / 10 : null,
          }
        : null,
      frontiers: sourceFrontiers.slice(0, 5).map(f => ({
        x: f.x,
        z: f.z,
        dir: f.dir ?? compassDir(player, f),
        dist: Number.isFinite(f.dist)
          ? f.dist
          : (validPoint(player) ? Math.round(Math.hypot(f.x - player.x, f.z - player.z) * 10) / 10 : null),
        score: f.score ?? null,
        walk_tiles: Number.isFinite(f.walk_tiles)
          ? f.walk_tiles
          : (Number.isFinite(f.walk_dist_world) ? Math.round((f.walk_dist_world / TILE_SIZE) * 10) / 10 : null),
        backtrack_risk: Number.isFinite(f.backtrack_risk) ? f.backtrack_risk : null,
        branch_id: f.branch_id ?? branchIdForPoint(f.x, f.z),
        rationale: typeof f.rationale === 'string' ? f.rationale : null,
      })),
    };
  }
  return {
    world_key: worldKey,
    shard,
    backend: result.backend ?? 'http',
    at,
    revealed_tiles: result.revealed_tiles ?? null,
    targets,
  };
}

export class MapPredictorClient {
  constructor({
    baseUrl = process.env.DST_MAP_PREDICTOR_URL ?? DEFAULT_URL,
    timeoutMs = DEFAULT_TIMEOUT_MS,
    httpRetryCooldownMs = DEFAULT_HTTP_RETRY_COOLDOWN_MS,
    fetchImpl = fetch,
    now = () => Date.now(),
    luaPredictFn = null,
    canUseLuaFn = null,
  } = {}) {
    this.baseUrl = baseUrl.replace(/\/$/, '');
    this.timeoutMs = timeoutMs;
    this.httpRetryCooldownMs = httpRetryCooldownMs;
    this.fetchImpl = fetchImpl;
    this.now = now;
    this.luaPredictFn = typeof luaPredictFn === 'function' ? luaPredictFn : null;
    this.canUseLuaFn = typeof canUseLuaFn === 'function' ? canUseLuaFn : null;
    this.tileMap = new RevealedTileMap();
    this.cache = new Map();
    this.seqBySlot = new Map();
    this.inflightKey = new Map();
    this.branchHistory = new Map();
    this.lastSummaries = new Map();
    this.latestSummary = null;
    this.lastFailureAt = -Infinity;
    this.httpHealthy = null;
    this.httpFailedAt = -Infinity;
  }

  observe(worldKey, observation, navigation) {
    this.tileMap.observe(worldKey, observation, navigation);
    if (worldKey && Array.isArray(navigation?.searched)) {
      const branches = navigation.searched
        .filter(entry => validPoint(entry))
        .slice(-128)
        .map(entry => ({
          x: entry.x,
          z: entry.z,
          visits: Number.isFinite(entry.visits) ? entry.visits : 1,
          branch_id: branchIdForPoint(entry.x, entry.z),
        }));
      this.branchHistory.set(worldKey, branches);
    }
  }

  isHttpCoolingDown() {
    return (this.now() - this.httpFailedAt) < this.httpRetryCooldownMs;
  }

  isInflight(worldKey, target) {
    if (!worldKey || !target) return false;
    return this.inflightKey.has(`${worldKey}|${target}`);
  }

  getLastSummary(worldKey = null, { maxAgeMs = 60_000 } = {}) {
    const summary = worldKey ? this.lastSummaries.get(worldKey) : this.latestSummary;
    if (!summary) return null;
    if (this.now() - summary.at > maxAgeMs) return null;
    return summary;
  }

  _recordSummary(worldKey, shard, player, result) {
    const summary = summarizePrediction(worldKey, shard, player, result, this.now());
    if (!summary) return;
    if (worldKey) this.lastSummaries.set(worldKey, summary);
    this.latestSummary = summary;
  }

  _cacheKey(worldKey, target, player, frontiers) {
    const gs = this.tileMap.gridSize(worldKey);
    const [ptx, pty] = validPoint(player) ? worldToTile(player.x, player.z, gs, gs) : [-1, -1];
    const rev = this.tileMap.revision(worldKey);
    return `${worldKey}|${target}|${ptx}:${pty}|r${rev}|${frontierFingerprint(frontiers)}`;
  }

  getCached(
    worldKey,
    target,
    {
      player,
      frontiers,
      maxAgeMs = CACHE_TTL_MS,
      maxTileDelta = DEFAULT_MAX_TILE_DELTA,
      maxRevisionDelta = DEFAULT_MAX_REVISION_DELTA,
      frontierMatchRadius = DEFAULT_FRONTIER_MATCH_RADIUS,
      strict = false,
    } = {},
  ) {
    const slot = `${worldKey}|${target}`;
    const entry = this.cache.get(slot);
    if (!entry) return null;
    if (this.now() - entry.at > maxAgeMs) {
      this.cache.delete(slot);
      return null;
    }
    if (player && frontiers) {
      const expected = this._cacheKey(worldKey, target, player, frontiers);
      if (entry.key === expected) return entry.prediction;
      if (strict) return null;
      const gs = this.tileMap.gridSize(worldKey);
      const [ptx, pty] = validPoint(player) ? worldToTile(player.x, player.z, gs, gs) : [-1, -1];
      const rev = this.tileMap.revision(worldKey);
      const tileDelta = Array.isArray(entry.playerTile)
        ? Math.hypot(ptx - entry.playerTile[0], pty - entry.playerTile[1])
        : Infinity;
      const revDelta = Number.isFinite(entry.revision) ? Math.abs(rev - entry.revision) : Infinity;
      if (tileDelta > maxTileDelta || revDelta > maxRevisionDelta) return null;
      const ranked = entry.prediction?.ranked_frontiers;
      if (!Array.isArray(ranked) || !ranked.length || !Array.isArray(frontiers) || !frontiers.length) {
        return null;
      }
      const hasFrontierOverlap = ranked.some(r =>
        validPoint(r) && frontiers.some(f => validPoint(f) && Math.hypot(r.x - f.x, r.z - f.z) <= frontierMatchRadius),
      );
      if (!hasFrontierOverlap) return null;
    }
    return entry.prediction;
  }

  _canUseLua(shard) {
    return Boolean(this.luaPredictFn && (!this.canUseLuaFn || this.canUseLuaFn(shard)));
  }

  _prepareTargets(shard, targets) {
    if (!Array.isArray(targets) || !targets.length) return { wireTargets: targets, remap: null };
    const wireTargets = [];
    const remap = [];
    let changed = false;
    for (const q of targets) {
      const canon = resolveTargetChannel(shard, q);
      if (canon && canon !== q) {
        wireTargets.push(canon);
        remap.push([q, canon]);
        changed = true;
      } else {
        wireTargets.push(q);
        remap.push([q, q]);
      }
    }
    return { wireTargets, remap: changed ? remap : null };
  }

  _restoreTargetLabels(result, remap) {
    if (!remap || !result?.predictions || typeof result.predictions !== 'object') return result;
    const restored = {};
    for (const [orig, canon] of remap) {
      if (Object.hasOwn(result.predictions, orig)) restored[orig] = result.predictions[orig];
      else if (Object.hasOwn(result.predictions, canon)) restored[orig] = result.predictions[canon];
    }
    for (const [k, v] of Object.entries(result.predictions)) {
      if (!Object.hasOwn(restored, k) && !remap.some(([, canon]) => canon === k)) restored[k] = v;
    }
    return { ...result, predictions: restored };
  }

  predict({
    worldKey,
    shard,
    player,
    frontiers = [],
    targets,
    topK = 5,
    renderPng = false,
    backend = 'auto',
    oracleOverlay = false,
    visitedBranches = null,
    timeoutMs = null,
  }) {
    if (!['auto', 'lua', 'http'].includes(backend)) {
      return Promise.reject(new Error(`Unsupported MapUNet backend: ${backend}; use "auto", "lua", or "http".`));
    }
    const { wireTargets, remap } = this._prepareTargets(shard, targets);
    if (backend === 'lua') {
      if (renderPng) {
        return Promise.reject(new Error('render_png requires backend="http" (127.0.0.1:8768) because PNG rendering runs in Python.'));
      }
      if (!this.luaPredictFn) {
        return Promise.reject(new Error('In-client pure-Lua MapUNet is not wired in this MapPredictorClient instance.'));
      }
      return this._predictLuaOnly({ worldKey, shard, player, frontiers, targets: wireTargets, topK, remap });
    }
    if (backend === 'http' || renderPng) {
      return this._predictHttp({
        worldKey, shard, player, frontiers, targets: wireTargets, topK, renderPng, oracleOverlay, visitedBranches, timeoutMs, remap,
        fallbackToLua: false,
      });
    }
    // backend === 'auto': prefer local CUDA 9.76M HTTP :8768 when healthy/eligible,
    // falling back cleanly to in-client pure-Lua MobileUNet-64 when HTTP is unavailable.
    if (!this.isHttpCoolingDown()) {
      return this._predictHttp({
        worldKey, shard, player, frontiers, targets: wireTargets, topK, renderPng, oracleOverlay, visitedBranches, timeoutMs, remap,
        fallbackToLua: this._canUseLua(shard),
      });
    }
    if (this._canUseLua(shard)) {
      return this._predictLuaWithHttpFallback({
        worldKey, shard, player, frontiers, targets: wireTargets, topK, renderPng, oracleOverlay, visitedBranches, timeoutMs, remap,
      });
    }
    return this._predictHttp({
      worldKey, shard, player, frontiers, targets: wireTargets, topK, renderPng, oracleOverlay, visitedBranches, timeoutMs, remap,
      fallbackToLua: false,
    });
  }

  async _predictLuaOnly({ worldKey, shard, player, frontiers, targets, topK, remap }) {
    const luaRes = await this.luaPredictFn({ worldKey, shard, player, frontiers, targets, topK });
    const mapped = this._restoreTargetLabels({ backend: 'lua', ...luaRes }, remap);
    this._recordSummary(worldKey, shard, player, mapped);
    return mapped;
  }

  async _predictLuaWithHttpFallback(args) {
    try {
      const luaRes = await this.luaPredictFn({
        worldKey: args.worldKey,
        shard: args.shard,
        player: args.player,
        frontiers: args.frontiers,
        targets: args.targets,
        topK: args.topK,
      });
      const mapped = this._restoreTargetLabels({ backend: 'lua', ...luaRes }, args.remap);
      this._recordSummary(args.worldKey, args.shard, args.player, mapped);
      return mapped;
    } catch (luaErr) {
      try {
        return await this._predictHttp({ ...args, fallbackToLua: false });
      } catch {
        throw luaErr;
      }
    }
  }

  async _predictHttp({
    worldKey,
    shard,
    player,
    frontiers = [],
    targets,
    topK = 5,
    renderPng = false,
    oracleOverlay = false,
    visitedBranches = null,
    timeoutMs = null,
    remap = null,
    fallbackToLua = false,
  }) {
    const exported = this.tileMap.exportForWorld(worldKey);
    const branches = normalizeBranches(visitedBranches ?? this.branchHistory.get(worldKey));
    const body = {
      shard,
      width: exported.width,
      height: exported.height,
      ...(validPoint(player) ? { player: { x: player.x, z: player.z } } : {}),
      revealed_tiles: exported.revealed_tiles,
      witnessed_pois: exported.witnessed_pois,
      frontiers: frontiers.slice(0, 512).map(f => ({
        x: f.x,
        z: f.z,
        ...(Number.isFinite(f.heading_x) ? { heading_x: f.heading_x } : {}),
        ...(Number.isFinite(f.heading_z) ? { heading_z: f.heading_z } : {}),
        ...(typeof f.branch_id === 'string' && f.branch_id ? { branch_id: f.branch_id } : {}),
      })),
      ...(branches.length ? { visited_branches: branches } : {}),
      ...(Array.isArray(targets) && targets.length ? { targets } : {}),
      top_k: topK,
      render_png: Boolean(renderPng),
      ...(oracleOverlay ? { oracle_overlay: true } : {}),
    };
    const effectiveTimeout = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : this.timeoutMs;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), effectiveTimeout);
    let httpErr;
    try {
      const res = await this.fetchImpl(`${this.baseUrl}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: controller.signal,
      });
      if (!res.ok) {
        const err = await res.text().catch(() => '');
        throw new Error(`Map predictor HTTP ${res.status}: ${err}`);
      }
      const parsed = await res.json();
      this.httpHealthy = true;
      this.httpFailedAt = -Infinity;
      const mapped = this._restoreTargetLabels({ backend: 'http', ...parsed }, remap);
      if (!oracleOverlay) this._recordSummary(worldKey, shard, player, mapped);
      return mapped;
    } catch (error) {
      this.httpHealthy = false;
      this.httpFailedAt = this.now();
      httpErr = error;
    } finally {
      clearTimeout(timer);
    }
    if (fallbackToLua && this._canUseLua(shard)) {
      try {
        const luaRes = await this.luaPredictFn({ worldKey, shard, player, frontiers, targets, topK });
        const mapped = this._restoreTargetLabels({ backend: 'lua', ...luaRes }, remap);
        if (!oracleOverlay) this._recordSummary(worldKey, shard, player, mapped);
        return mapped;
      } catch {
        throw httpErr;
      }
    }
    throw httpErr;
  }

  /** Non-blocking background refresh used by SurvivalTasks.update(). */
  refreshAsync({ worldKey, shard, player, frontiers, target, visitedBranches = null, timeoutMs = null }) {
    if (!worldKey || !shard || !target || !validPoint(player) || !frontiers?.length) return;
    if (this.now() - this.lastFailureAt < 10_000) return;
    if (this.tileMap.size(worldKey) < 8) return;
    const slot = `${worldKey}|${target}`;
    const ck = this._cacheKey(worldKey, target, player, frontiers);
    const gs = this.tileMap.gridSize(worldKey);
    const playerTile = worldToTile(player.x, player.z, gs, gs);
    const rev = this.tileMap.revision(worldKey);
    const latest = this.cache.get(slot);
    if (latest?.key === ck && this.now() - latest.at <= CACHE_TTL_MS) return;
    if (this.inflightKey.get(slot) === ck) return;
    // Avoid redundant refreshes on tiny 1-tile jitters while a fresh bounded prediction is still warm.
    if (latest && this.now() - latest.at <= 1500 && Array.isArray(latest.playerTile)
      && Math.hypot(playerTile[0] - latest.playerTile[0], playerTile[1] - latest.playerTile[1]) < 2
      && Math.abs(rev - (latest.revision ?? rev)) < 4) {
      const stillValid = this.getCached(worldKey, target, { player, frontiers });
      if (stillValid) return;
    }

    const seq = (this.seqBySlot.get(slot) ?? 0) + 1;
    this.seqBySlot.set(slot, seq);
    this.inflightKey.set(slot, ck);

    void this.predict({ worldKey, shard, player, frontiers, targets: [target], topK: 3, visitedBranches, timeoutMs })
      .then(result => {
        // Discard out-of-order responses superseded by a newer request
        if (this.seqBySlot.get(slot) !== seq) return;
        const pred = result?.predictions?.[target];
        if (pred) {
          this.cache.set(slot, {
            key: ck,
            prediction: pred,
            at: this.now(),
            playerTile,
            revision: rev,
            backend: result.backend ?? 'http',
          });
        } else {
          this.cache.delete(slot);
        }
      })
      .catch(() => {
        if (this.seqBySlot.get(slot) !== seq) return;
        this.cache.delete(slot);
        this.lastFailureAt = this.now();
      })
      .finally(() => {
        if (this.seqBySlot.get(slot) === seq && this.inflightKey.get(slot) === ck) {
          this.inflightKey.delete(slot);
        }
      });
  }

  /**
   * Short bounded-timeout warm fetch for async callers at leg boundaries
   * (returns cached prediction immediately if warm, else awaits fast :8768 / Lua up to `timeoutMs`).
   */
  async awaitWarmPrediction({ worldKey, shard, player, frontiers, target, visitedBranches = null, timeoutMs = 150 }) {
    if (!worldKey || !shard || !target || !validPoint(player) || !frontiers?.length) return null;
    const warm = this.getCached(worldKey, target, { player, frontiers });
    if (warm) return warm;
    if (this.tileMap.size(worldKey) < 8) return null;
    try {
      const res = await this.predict({
        worldKey,
        shard,
        player,
        frontiers,
        targets: [target],
        topK: 3,
        visitedBranches,
        timeoutMs,
      });
      const pred = res?.predictions?.[target] ?? null;
      if (pred) {
        const gs = this.tileMap.gridSize(worldKey);
        const slot = `${worldKey}|${target}`;
        this.cache.set(slot, {
          key: this._cacheKey(worldKey, target, player, frontiers),
          prediction: pred,
          at: this.now(),
          playerTile: worldToTile(player.x, player.z, gs, gs),
          revision: this.tileMap.revision(worldKey),
          backend: res.backend ?? 'http',
        });
      }
      return pred;
    } catch {
      return null;
    }
  }
}
