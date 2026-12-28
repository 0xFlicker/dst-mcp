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

const validPoint = p => Number.isFinite(p?.x) && Number.isFinite(p?.z);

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
// per shard. Covers high-signal UNet POIs and rare landmarks not already emitted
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

// Explicit shard-scoped `find_poi` taxonomy: exact witnessed prefabs & terrain
// completion criteria. Prefabs marked `requiresWatch: true` rely on dynamic
// `poi_watch` -> `observation.watched_pois` in mod adapter >= 0.19.68.
const FIND_POI_SPECS = {
  surface: {
    poi_pigking: { channel: 'poi_pigking', prefabs: ['pigking'], aliases: ['pig_king', 'pig king', 'pigking'] },
    biome_pig_king: { channel: 'biome_pig_king', prefabs: ['pigking', 'statueglommer'], aliases: ['pig_king_biome', 'pig king biome'] },
    poi_pighouse: { channel: 'poi_pighouse', prefabs: ['pighouse'], aliases: ['pighouse', 'pig_house', 'pig_houses', 'pig houses', 'pigskin'] },
    poi_pigtorch: { channel: 'poi_pigtorch', prefabs: ['pigtorch'], requiresWatch: true, aliases: ['pigtorch', 'pig_torch', 'pig torch'] },
    poi_grass: { channel: 'poi_grass', prefabs: ['grass'], aliases: ['grass', 'cutgrass'] },
    poi_gold_rock: { channel: 'poi_gold_rock', prefabs: ['rock2'], aliases: ['gold', 'goldnugget', 'gold_rock', 'gold_rocks', 'gold rock', 'gold rocks', 'rock2'] },
    poi_boulder_rock: { channel: 'poi_boulder_rock', prefabs: ['rock1', 'rock_flintless', 'rock_flintless_med', 'rock_moon'], aliases: ['rocks', 'flint', 'nitre', 'boulder'] },
    poi_twigs: { channel: 'poi_twigs', prefabs: ['sapling', 'sapling_moon', 'twiggytree'], aliases: ['twigs', 'sapling', 'twiggy'] },
    poi_berrybush: { channel: 'poi_berrybush', prefabs: ['berrybush', 'berrybush2', 'berrybush_juicy'], aliases: ['berries', 'berry', 'berrybush'] },
    poi_reeds: { channel: 'poi_reeds', prefabs: ['reeds'], requiresWatch: true, aliases: ['reeds'] },
    biome_swamp: { channel: 'biome_swamp', prefabs: ['reeds', 'mermhouse', 'merm'], terrainTypes: ['MARSH'], aliases: ['swamp', 'marsh'] },
    poi_beefalo: { channel: 'poi_beefalo', prefabs: ['beefalo'], aliases: ['beefalo', 'meat'] },
    biome_savanna: { channel: 'biome_savanna', prefabs: ['beefalo'], terrainTypes: ['SAVANNA'], aliases: ['savanna'] },
    poi_spiderden: { channel: 'poi_spiderden', prefabs: ['spiderden'], aliases: ['spider', 'spiders', 'silk', 'spiderden'] },
    poi_tallbirdnest: { channel: 'poi_tallbirdnest', prefabs: ['tallbirdnest'], aliases: ['tallbird', 'tallbirdnest'] },
    poi_beehive: { channel: 'poi_beehive', prefabs: ['beehive', 'wasphive'], requiresWatch: true, aliases: ['bees', 'beehive'] },
    poi_walrus_camp: { channel: 'poi_walrus_camp', prefabs: ['walrus_camp'], requiresWatch: true, aliases: ['walrus', 'mactusk', 'walrus_camp'] },
    poi_cave_entrance: { channel: 'poi_cave_entrance', prefabs: ['cave_entrance', 'cave_entrance_open'], aliases: ['sinkhole', 'cave_entrance'] },
    poi_wormhole: { channel: 'poi_wormhole', prefabs: ['wormhole'], aliases: ['wormhole'] },
    poi_clockworks: { channel: 'poi_clockworks', prefabs: ['bishop', 'knight', 'rook', 'sculpture_rook', 'sculpture_bishop', 'sculpture_knight'], aliases: ['clockworks', 'gears'] },
    poi_moonbase: { channel: 'poi_moonbase', prefabs: ['moonbase'], requiresWatch: true, aliases: ['moonstone', 'moonbase'] },
    poi_glommer: { channel: 'poi_glommer', prefabs: ['statueglommer'], requiresWatch: true, aliases: ['glommer', 'statueglommer'] },
    poi_dragonfly: { channel: 'poi_dragonfly', prefabs: ['dragonfly_spawner', 'lava_pond'], requiresWatch: true, aliases: ['dragonfly', 'dragonfly_spawner'] },
    poi_oasis: { channel: 'poi_oasis', prefabs: ['oasislake'], requiresWatch: true, aliases: ['oasis', 'oasislake'] },
    poi_cactus: { channel: 'poi_cactus', prefabs: ['cactus', 'oasis_cactus'], aliases: ['cactus'] },
    poi_gravestone: { channel: 'poi_gravestone', prefabs: ['gravestone', 'mound'], aliases: ['gravestone'] },
    poi_resurrectionstone: { channel: 'poi_resurrectionstone', prefabs: ['resurrectionstone'], aliases: ['touchstone', 'resurrectionstone'] },
    biome_forest: { channel: 'biome_forest', prefabs: [], terrainTypes: ['FOREST'], aliases: ['forest', 'livinglog'] },
  },
  caves: {
    poi_lightbulb: { channel: 'poi_lightbulb', prefabs: ['flower_cave', 'flower_cave_double', 'flower_cave_triple'], aliases: ['light_bulbs', 'light bulbs', 'light_bulb', 'light bulb', 'lightbulb', 'lightbulbs', 'light bubls', 'flower_cave'] },
    biome_mud: { channel: 'biome_mud', prefabs: [], terrainTypes: ['MUD'], aliases: ['mud', 'mud_biome', 'mud biome'] },
    poi_glowberry: { channel: 'poi_glowberry', prefabs: ['wormlight_plant'], aliases: ['glowberries', 'glowberry', 'wormlight', 'wormlight_plant'] },
    biome_ruins_all: { channel: 'biome_ruins_all', prefabs: ['ancient_altar', 'ancient_altar_broken', 'nightmarelight'], terrainTypes: ['TILES', 'TILES_GLOW', 'TRIM', 'TRIM_GLOW', 'BRICK', 'BRICK_GLOW'], aliases: ['ruins', 'the_ruins', 'the ruins'] },
    biome_labyrinth: { channel: 'biome_labyrinth', prefabs: ['minotaur'], terrainTypes: ['BRICK', 'BRICK_GLOW'], aliases: ['labyrinth'] },
    poi_ancient_altar: { channel: 'poi_ancient_altar', prefabs: ['ancient_altar', 'ancient_altar_broken'], aliases: ['ancient_altar', 'altar', 'pseudoscience', 'ancient_pseudo_science_station', 'ancient pseudo science station', 'ancient_pseudoscience_station', 'ancient psuedo sciene station'] },
    poi_ancient_guardian: { channel: 'poi_ancient_guardian', prefabs: ['minotaur', 'minotaurchest'], aliases: ['ancient_guardian', 'ancient guardian', 'the_ancient_guardian', 'the ancient guardian', 'guardian', 'minotaur'] },
    poi_lichen: { channel: 'poi_lichen', prefabs: ['lichen'], aliases: ['lichen'] },
    poi_cave_banana: { channel: 'poi_cave_banana', prefabs: ['cave_banana_tree'], aliases: ['banana', 'cave_banana', 'cave_banana_tree'] },
    poi_cave_exit: { channel: 'poi_cave_exit', prefabs: ['cave_exit'], aliases: ['stairs', 'cave_exit'] },
    poi_tentacle_pillar: { channel: 'poi_tentacle_pillar', prefabs: ['tentacle_pillar', 'tentacle_pillar_atrium'], requiresWatch: true, aliases: ['tentacle', 'tentacle_pillar'] },
    poi_monkeybarrel: { channel: 'poi_monkeybarrel', prefabs: ['monkeybarrel'], aliases: ['monkey', 'monkeybarrel'] },
    poi_dropperweb: { channel: 'poi_dropperweb', prefabs: ['dropperweb'], aliases: ['dropperweb'] },
    poi_rabbithouse: { channel: 'poi_rabbithouse', prefabs: ['rabbithouse'], requiresWatch: true, aliases: ['bunnyman', 'rabbithouse'] },
    poi_spiderhole: { channel: 'poi_spiderhole', prefabs: ['spiderhole'], requiresWatch: true, aliases: ['spiderhole'] },
    poi_slurtlehole: { channel: 'poi_slurtlehole', prefabs: ['slurtlehole'], requiresWatch: true, aliases: ['slurtle', 'slurtlehole'] },
    poi_stalagmite: { channel: 'poi_stalagmite', prefabs: ['stalagmite', 'stalagmite_tall', 'stalagmite_med', 'stalagmite_low'], aliases: ['stalagmite', 'goldnugget', 'rocks', 'flint'] },
    poi_mushtree: { channel: 'poi_mushtree', prefabs: ['mushtree_tall', 'mushtree_medium', 'mushtree_small', 'mushtree_moon'], aliases: ['mushtree'] },
    poi_ruins_clockworks: { channel: 'poi_ruins_clockworks', prefabs: ['bishop_nightmare', 'knight_nightmare', 'rook_nightmare', 'ruins_statue_head', 'ruins_statue_mage'], aliases: ['clockworks', 'gears'] },
    poi_nightmarelight: { channel: 'poi_nightmarelight', prefabs: ['nightmarelight', 'nightmarefissure'], aliases: ['nightmare', 'nightmarelight'] },
    poi_toadstool: { channel: 'poi_toadstool', prefabs: ['toadstool_cap'], requiresWatch: true, aliases: ['toadstool', 'toadstool_cap'] },
    poi_archive_poi: { channel: 'poi_archive_poi', prefabs: ['archive_orchestrina_main', 'archive_moon_statue', 'archive_switch'], requiresWatch: true, aliases: ['archive', 'archive_poi', 'orchestrina'] },
  },
};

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

export class MapPredictorClient {
  constructor({ baseUrl = process.env.DST_MAP_PREDICTOR_URL ?? DEFAULT_URL, timeoutMs = DEFAULT_TIMEOUT_MS, fetchImpl = fetch, now = () => Date.now(), luaPredictFn = null, canUseLuaFn = null } = {}) {
    this.baseUrl = baseUrl.replace(/\/$/, '');
    this.timeoutMs = timeoutMs;
    this.fetchImpl = fetchImpl;
    this.now = now;
    this.luaPredictFn = typeof luaPredictFn === 'function' ? luaPredictFn : null;
    this.canUseLuaFn = typeof canUseLuaFn === 'function' ? canUseLuaFn : null;
    this.tileMap = new RevealedTileMap();
    this.cache = new Map();
    this.seqBySlot = new Map();
    this.inflightKey = new Map();
    this.lastFailureAt = -Infinity;
  }

  observe(worldKey, observation, navigation) {
    this.tileMap.observe(worldKey, observation, navigation);
  }

  _cacheKey(worldKey, target, player, frontiers) {
    const gs = this.tileMap.gridSize(worldKey);
    const [ptx, pty] = validPoint(player) ? worldToTile(player.x, player.z, gs, gs) : [-1, -1];
    const rev = this.tileMap.revision(worldKey);
    return `${worldKey}|${target}|${ptx}:${pty}|r${rev}|${frontierFingerprint(frontiers)}`;
  }

  getCached(worldKey, target, { player, frontiers, maxAgeMs = CACHE_TTL_MS } = {}) {
    const slot = `${worldKey}|${target}`;
    const entry = this.cache.get(slot);
    if (!entry) return null;
    if (this.now() - entry.at > maxAgeMs) {
      this.cache.delete(slot);
      return null;
    }
    if (player && frontiers) {
      const expected = this._cacheKey(worldKey, target, player, frontiers);
      if (entry.key !== expected) return null;
    }
    return entry.prediction;
  }

  predict({ worldKey, shard, player, frontiers = [], targets, topK = 5, renderPng = false, backend = 'auto', oracleOverlay = false }) {
    if (!['auto', 'lua', 'http'].includes(backend)) {
      return Promise.reject(new Error(`Unsupported MapUNet backend: ${backend}; use "auto", "lua", or "http".`));
    }
    if (backend === 'lua') {
      if (renderPng) {
        return Promise.reject(new Error('render_png requires backend="http" (127.0.0.1:8768) because PNG rendering runs in Python.'));
      }
      if (!this.luaPredictFn) {
        return Promise.reject(new Error('In-client pure-Lua MapUNet is not wired in this MapPredictorClient instance.'));
      }
      return Promise.resolve().then(() => this.luaPredictFn({ worldKey, shard, player, frontiers, targets, topK }));
    }
    if (backend === 'auto' && !renderPng && this.luaPredictFn && (!this.canUseLuaFn || this.canUseLuaFn(shard))) {
      return this._predictLuaWithHttpFallback({ worldKey, shard, player, frontiers, targets, topK, renderPng });
    }
    return this._predictHttp({ worldKey, shard, player, frontiers, targets, topK, renderPng, oracleOverlay });
  }

  async _predictLuaWithHttpFallback({ worldKey, shard, player, frontiers, targets, topK, renderPng }) {
    try {
      return await this.luaPredictFn({ worldKey, shard, player, frontiers, targets, topK });
    } catch (luaErr) {
      // Under backend="auto", gracefully fall back to loopback HTTP :8768 if available;
      // if HTTP is also unavailable, surface the primary Lua error cleanly.
      try {
        return await this._predictHttp({ worldKey, shard, player, frontiers, targets, topK, renderPng });
      } catch {
        throw luaErr;
      }
    }
  }

  async _predictHttp({ worldKey, shard, player, frontiers = [], targets, topK = 5, renderPng = false, oracleOverlay = false }) {
    const exported = this.tileMap.exportForWorld(worldKey);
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
      })),
      ...(Array.isArray(targets) && targets.length ? { targets } : {}),
      top_k: topK,
      render_png: Boolean(renderPng),
      ...(oracleOverlay ? { oracle_overlay: true } : {}),
    };
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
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
      return await res.json();
    } finally {
      clearTimeout(timer);
    }
  }

  /** Non-blocking background refresh used by SurvivalTasks.update(). */
  refreshAsync({ worldKey, shard, player, frontiers, target }) {
    if (!worldKey || !shard || !target || !validPoint(player) || !frontiers?.length) return;
    if (this.now() - this.lastFailureAt < 10_000) return;
    if (this.tileMap.size(worldKey) < 8) return;
    const slot = `${worldKey}|${target}`;
    const ck = this._cacheKey(worldKey, target, player, frontiers);
    const latest = this.cache.get(slot);
    if (latest?.key === ck && this.now() - latest.at <= CACHE_TTL_MS) return;
    if (this.inflightKey.get(slot) === ck) return;

    const seq = (this.seqBySlot.get(slot) ?? 0) + 1;
    this.seqBySlot.set(slot, seq);
    this.inflightKey.set(slot, ck);

    void this.predict({ worldKey, shard, player, frontiers, targets: [target], topK: 3 })
      .then(result => {
        // Discard out-of-order responses superseded by a newer request
        if (this.seqBySlot.get(slot) !== seq) return;
        const pred = result?.predictions?.[target];
        if (pred) {
          this.cache.set(slot, { key: ck, prediction: pred, at: this.now() });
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
}
