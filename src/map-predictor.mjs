/**
 * Client-side uncapped revealed-tile tracker and loopback HTTP client for the
 * 1:1 tile DST MapUNet inference server (`map_model/serve.py`, default port 8768).
 *
 * Strictly honors fog-of-war: tiles are recorded ONLY from `observation.map_samples`
 * and `observation.terrain` (already `CanSeePointOnMiniMap`-gated in `mod/modmain.lua`),
 * and witnessed POIs are recorded ONLY from client-observed structures/targets.
 * Gracefully returns `null` when the local prediction server is offline.
 */

const NATIVE_SIZE = 425;
const TILE_SIZE = 4;
const DEFAULT_URL = 'http://127.0.0.1:8768';
const DEFAULT_TIMEOUT_MS = 450;

const validPoint = p => Number.isFinite(p?.x) && Number.isFinite(p?.z);

export function worldToTile(x, z, width = NATIVE_SIZE, height = NATIVE_SIZE) {
  return [
    Math.floor(x / TILE_SIZE + width / 2),
    Math.floor(z / TILE_SIZE + height / 2),
  ];
}

// Map dst-mcp resource/goal names to canonical MapUNet channel names per shard.
const NEED_TO_TARGET = {
  surface: {
    goldnugget: 'poi_gold_rock',
    nitre: 'poi_boulder_rock',
    rocks: 'poi_boulder_rock',
    flint: 'poi_boulder_rock',
    cutgrass: 'poi_grass',
    twigs: 'poi_twigs',
    berries: 'poi_berrybush',
    reeds: 'poi_reeds',
    pigskin: 'poi_pighouse',
    livinglog: 'biome_forest',
    meat: 'poi_beefalo',
    silk: 'poi_spiderden',
    spider: 'poi_spiderden',
    cave_entrance: 'poi_cave_entrance',
    gears: 'poi_clockworks',
  },
  caves: {
    lightbulb: 'poi_lightbulb',
    glowberry: 'poi_glowberry',
    wormlight: 'poi_glowberry',
    lichen: 'poi_lichen',
    monkeybarrel: 'poi_monkeybarrel',
    dropperweb: 'poi_dropperweb',
    labyrinth: 'poi_ancient_guardian',
    ancient_altar: 'poi_ancient_altar',
    ancient_guardian: 'poi_ancient_guardian',
    ruins: 'biome_ruins_all',
    mud: 'biome_mud',
    cave_exit: 'poi_cave_exit',
    goldnugget: 'poi_stalagmite',
    rocks: 'poi_stalagmite',
    flint: 'poi_stalagmite',
    gears: 'poi_ruins_clockworks',
  },
};

export function targetForGoal(shard, goal, fallbackNeed) {
  if (!shard || !['surface', 'caves'].includes(shard)) return null;
  if (goal?.type === 'find_poi' && typeof goal.target === 'string' && goal.target.trim()) {
    return goal.target.trim();
  }
  if (goal?.type === 'labyrinth' && shard === 'caves') return 'poi_ancient_guardian';
  if (goal?.type === 'scout' && typeof goal.prefab === 'string') {
    return NEED_TO_TARGET[shard][goal.prefab] ?? goal.prefab;
  }
  if (goal?.type === 'gather' && typeof goal.product === 'string') {
    return NEED_TO_TARGET[shard][goal.product] ?? null;
  }
  if (goal?.type === 'hunt' && shard === 'surface') return 'poi_beefalo';
  if (typeof fallbackNeed === 'string') {
    return NEED_TO_TARGET[shard][fallbackNeed] ?? null;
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
      w = { tiles: new Map(), pois: new Map() };
      this.worlds.set(worldKey, w);
      while (this.worlds.size > 8) this.worlds.delete(this.worlds.keys().next().value);
    }
    return w;
  }

  observe(worldKey, observation, navigation) {
    if (!worldKey || !observation || observation.lifecycle !== 'in_game' || observation.observation_failed) return;
    const w = this._world(worldKey);
    const addSample = sample => {
      if (!validPoint(sample)) return;
      const [tx, ty] = worldToTile(sample.x, sample.z);
      if (tx < 0 || tx >= NATIVE_SIZE || ty < 0 || ty >= NATIVE_SIZE) return;
      const key = `${tx}:${ty}`;
      const tile = Number.isInteger(sample.tile) ? sample.tile : 0;
      const passable = typeof sample.passable === 'boolean' ? (sample.passable ? 1 : 0) : null;
      const road = sample.road === true ? 1 : 0;
      w.tiles.set(key, [tx, ty, tile, passable, road]);
    };
    if (Array.isArray(observation.map_samples)) observation.map_samples.forEach(addSample);
    if (observation.terrain) addSample(observation.terrain);
    if (Array.isArray(navigation?.coverage) && w.tiles.size === 0) {
      navigation.coverage.forEach(addSample);
    }

    const addPoi = item => {
      if (!validPoint(item) || typeof item.prefab !== 'string' || !item.prefab) return;
      const [tx, ty] = worldToTile(item.x, item.z);
      if (tx < 0 || tx >= NATIVE_SIZE || ty < 0 || ty >= NATIVE_SIZE) return;
      w.pois.set(`${item.prefab}:${tx}:${ty}`, [tx, ty, item.prefab]);
    };
    if (Array.isArray(observation.structures)) observation.structures.forEach(addPoi);
    if (Array.isArray(observation.targets)) observation.targets.forEach(addPoi);
    if (Array.isArray(navigation?.structures)) navigation.structures.forEach(addPoi);
    if (Array.isArray(navigation?.resources)) navigation.resources.forEach(addPoi);
  }

  exportForWorld(worldKey) {
    const w = this.worlds.get(worldKey);
    if (!w) return { revealed_tiles: [], witnessed_pois: [] };
    return {
      revealed_tiles: [...w.tiles.values()],
      witnessed_pois: [...w.pois.values()],
    };
  }

  size(worldKey) {
    return this.worlds.get(worldKey)?.tiles.size ?? 0;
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

export class MapPredictorClient {
  constructor({ baseUrl = process.env.DST_MAP_PREDICTOR_URL ?? DEFAULT_URL, timeoutMs = DEFAULT_TIMEOUT_MS, fetchImpl = fetch } = {}) {
    this.baseUrl = baseUrl.replace(/\/$/, '');
    this.timeoutMs = timeoutMs;
    this.fetchImpl = fetchImpl;
    this.tileMap = new RevealedTileMap();
    this.cache = new Map();
    this.inflight = new Set();
    this.lastFailureAt = 0;
  }

  observe(worldKey, observation, navigation) {
    this.tileMap.observe(worldKey, observation, navigation);
  }

  _cacheKey(worldKey, target, player, tileCount) {
    const px = Math.floor((player?.x ?? 0) / 16);
    const pz = Math.floor((player?.z ?? 0) / 16);
    const bucket = Math.floor(tileCount / 32);
    return `${worldKey}|${target}|${px}:${pz}|${bucket}`;
  }

  getCached(worldKey, target) {
    return this.cache.get(`${worldKey}|${target}`)?.prediction ?? null;
  }

  async predict({ worldKey, shard, player, frontiers = [], targets, topK = 5, renderPng = false }) {
    const exported = this.tileMap.exportForWorld(worldKey);
    const body = {
      shard,
      player: validPoint(player) ? { x: player.x, z: player.z } : undefined,
      revealed_tiles: exported.revealed_tiles,
      witnessed_pois: exported.witnessed_pois,
      frontiers: frontiers.map(f => ({
        x: f.x,
        z: f.z,
        ...(Number.isFinite(f.heading_x) ? { heading_x: f.heading_x } : {}),
        ...(Number.isFinite(f.heading_z) ? { heading_z: f.heading_z } : {}),
      })),
      ...(Array.isArray(targets) && targets.length ? { targets } : {}),
      top_k: topK,
      render_png: Boolean(renderPng),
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
    // Back off 10s when the local Python server is offline so gameplay stays zero-overhead.
    if (Date.now() - this.lastFailureAt < 10_000) return;
    const tileCount = this.tileMap.size(worldKey);
    if (tileCount < 8) return;
    const ck = this._cacheKey(worldKey, target, player, tileCount);
    const latest = this.cache.get(`${worldKey}|${target}`);
    if (latest?.key === ck || this.inflight.has(ck)) return;
    this.inflight.add(ck);
    void this.predict({ worldKey, shard, player, frontiers, targets: [target], topK: 3 })
      .then(result => {
        const pred = result?.predictions?.[target];
        if (pred) this.cache.set(`${worldKey}|${target}`, { key: ck, prediction: pred, at: Date.now() });
      })
      .catch(() => {
        this.lastFailureAt = Date.now();
      })
      .finally(() => {
        this.inflight.delete(ck);
      });
  }
}
