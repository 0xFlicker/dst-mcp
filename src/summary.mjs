import { resolveFindPoiSpec } from './map-predictor.mjs';

const list = value => (Array.isArray(value) ? value : []);
const validPoint = p => Number.isFinite(p?.x) && Number.isFinite(p?.z);
const round1 = n => (Number.isFinite(n) ? Math.round(n * 10) / 10 : null);
const round2 = n => (Number.isFinite(n) ? Math.round(n * 100) / 100 : null);

// +x is East, +z is North (matching src/incident.mjs map orientation).
const COMPASS = ['E', 'NE', 'N', 'NW', 'W', 'SW', 'S', 'SE'];

export function compassDir(dx, dz) {
  if (!Number.isFinite(dx) || !Number.isFinite(dz)) return null;
  if (Math.hypot(dx, dz) < 0.5) return 'here';
  const octant = Math.round((Math.atan2(dz, dx) / (Math.PI / 4)) + 8) % 8;
  return COMPASS[octant];
}

export function relativePolar(origin, target) {
  if (!validPoint(origin) || !validPoint(target)) return { dir: null, dist: null };
  const dx = target.x - origin.x;
  const dz = target.z - origin.z;
  const dist = Math.hypot(dx, dz);
  return { dir: compassDir(dx, dz), dist: round1(dist) };
}

// Harvestable, workable, or huntable source -> yields mapping.
// Supplements live observation target.product / target.products for mobs, structures & POIs.
export const SOURCE_YIELDS = Object.freeze({
  // Rocks & minerals
  rock1: ['rocks', 'flint', 'nitre'],
  rock2: ['goldnugget', 'rocks', 'flint'],
  rock_flintless: ['rocks'],
  rock_flintless_med: ['rocks'],
  rock_flintless_low: ['rocks'],
  rock_moon: ['moonrocknugget', 'rocks', 'flint'],
  stalagmite: ['rocks', 'flint', 'goldnugget'],
  stalagmite_full: ['rocks', 'flint', 'goldnugget'],
  stalagmite_med: ['rocks', 'flint', 'goldnugget'],
  stalagmite_low: ['rocks', 'flint'],
  stalagmite_tall: ['rocks', 'flint', 'goldnugget'],
  stalagmite_tall_full: ['rocks', 'flint', 'goldnugget'],
  stalagmite_tall_med: ['rocks', 'flint', 'goldnugget'],
  stalagmite_tall_low: ['rocks', 'flint'],
  // Pig & Ruins structures
  pighouse: ['pigskin', 'boards', 'cutstone'],
  pighead: ['pigskin', 'twigs'],
  ruins_statue_head: ['thulecite', 'redgem', 'bluegem', 'purplegem', 'yellowgem', 'orangegem', 'greengem'],
  ruins_statue_head_nogem: ['thulecite'],
  ruins_statue_mage: ['thulecite', 'redgem', 'bluegem', 'purplegem', 'yellowgem', 'orangegem', 'greengem'],
  ruins_statue_mage_nogem: ['thulecite'],
  minotaurchest: ['yellowstaff', 'ruinshat', 'armorruins', 'yellowamulet', 'ruins_bat', 'orangestaff', 'thulecite'],
  // Flora & cave light/food
  sapling: ['twigs'],
  sapling_moon: ['twigs'],
  twiggytree: ['twigs', 'log'],
  grass: ['cutgrass'],
  reeds: ['cutreeds'],
  evergreen: ['log'],
  evergreen_sparse: ['log'],
  deciduoustree: ['log'],
  evergreen_stump: ['log'],
  livingtree: ['livinglog'],
  livingtree_halloween: ['livinglog'],
  carrot_planted: ['carrot'],
  berrybush: ['berries'],
  berrybush2: ['berries'],
  berrybush_juicy: ['berries_juicy'],
  cactus: ['cactus_meat'],
  oasis_cactus: ['cactus_meat'],
  flower: ['petals'],
  green_mushroom: ['green_cap'],
  blue_mushroom: ['blue_cap'],
  red_mushroom: ['red_cap'],
  flower_cave: ['lightbulb'],
  flower_cave_double: ['lightbulb'],
  flower_cave_triple: ['lightbulb'],
  wormlight_plant: ['wormlight_lesser'],
  lichen: ['cutlichen'],
  cave_banana_tree: ['cave_banana'],
  tumbleweed: ['cutgrass', 'twigs'],
  // Mobs
  beefalo: ['meat', 'beefalowool'],
  tallbird: ['meat'],
  catcoon: ['meat'],
  koalefant_summer: ['meat'],
  koalefant_winter: ['meat'],
  pigman: ['meat', 'pigskin'],
  pigguard: ['meat', 'pigskin'],
  mole: ['mole', 'smallmeat'],
  butterfly: ['butterflywings', 'butter'],
  worm: ['wormlight', 'monstermeat'],
  spider: ['monstermeat', 'silk', 'spidergland'],
  spider_warrior: ['monstermeat', 'silk', 'spidergland'],
  spider_hider: ['monstermeat', 'silk', 'spidergland'],
  spider_spitter: ['monstermeat', 'silk', 'spidergland'],
  spider_dropper: ['monstermeat', 'silk', 'spidergland'],
  crawlinghorror: ['nightmarefuel'],
  terrorbeak: ['nightmarefuel'],
  crawlingnightmare: ['nightmarefuel'],
  nightmarebeak: ['nightmarefuel'],
  ruinsnightmare: ['nightmarefuel'],
  bishop: ['gears', 'purplegem'],
  knight: ['gears'],
  rook: ['gears'],
  bishop_nightmare: ['gears', 'purplegem', 'nightmarefuel'],
  knight_nightmare: ['gears', 'nightmarefuel'],
  rook_nightmare: ['gears', 'nightmarefuel'],
  minotaur: ['minotaurhorn', 'meat'],
});

// Fallback recipe ingredient map for common expedition recipes when not yet in observation.recipes.
export const STATIC_RECIPE_INGREDIENTS = Object.freeze({
  torch: ['cutgrass', 'twigs'],
  axe: ['twigs', 'flint'],
  pickaxe: ['twigs', 'flint'],
  shovel: ['twigs', 'flint'],
  hammer: ['twigs', 'rocks', 'cutgrass'],
  spear: ['twigs', 'rope', 'flint'],
  rope: ['cutgrass'],
  boards: ['log'],
  cutstone: ['rocks'],
  transistor: ['goldnugget', 'cutstone'],
  researchlab: ['goldnugget', 'log', 'rocks'],
  researchlab2: ['boards', 'cutstone', 'transistor'],
  backpack: ['cutgrass', 'twigs'],
  armorwood: ['log', 'rope'],
  footballhat: ['pigskin', 'rope'],
  hambat: ['pigskin', 'twigs', 'meat'],
  lantern: ['lightbulb', 'twigs', 'rope'],
  goldenaxe: ['twigs', 'goldnugget'],
  goldenpickaxe: ['twigs', 'goldnugget'],
  campfire: ['cutgrass', 'log'],
  molehat: ['mole', 'transistor', 'wormlight'],
  nightmare_timepiece: ['thulecite', 'nightmarefuel'],
  yellowamulet: ['thulecite', 'nightmarefuel', 'yellowgem'],
  ruins_bat: ['livinglog', 'thulecite', 'nightmarefuel'],
  ruinshat: ['thulecite', 'nightmarefuel'],
  armorruins: ['thulecite', 'nightmarefuel'],
});

// High-signal default items used only when the Agent has no explicit interests or active goal items.
export const DEFAULT_INTEREST_ITEMS = Object.freeze([
  'goldnugget', 'pigskin', 'meat', 'lightbulb', 'wormlight', 'wormlight_lesser',
  'thulecite', 'nightmarefuel', 'panflute', 'minotaurhorn', 'yellowstaff',
  'flint', 'rocks', 'cutgrass', 'twigs', 'blue_cap', 'green_cap', 'carrot',
]);

const KEY_POI_STRUCTURES = new Set([
  'wormhole', 'cave_entrance', 'cave_entrance_open', 'cave_exit',
  'researchlab', 'researchlab2', 'ancient_altar', 'ancient_altar_broken',
  'daywalker_pillar', 'tentacle_pillar', 'tentacle_pillar_atrium', 'pillar_ruins',
  'minotaurchest', 'pigking', 'resurrectionstone', 'statueglommer', 'moonbase',
  'oasislake', 'dragonfly_spawner', 'tallbirdnest', 'spiderden', 'monkeybarrel',
  'dropperweb', 'lichen', 'nightmarelight', 'nightmarefissure', 'pighouse',
  'pighead', 'livingtree', 'livingtree_halloween', 'rabbithouse', 'toadstool_cap',
  'multiplayer_portal', 'multiplayer_portal_moonrock', 'campfire', 'firepit', 'cookpot',
]);

const LIGHT_GEAR_PREFABS = new Set(['torch', 'lantern', 'molehat', 'yellowamulet']);

export function createInterests() {
  return {
    items: new Set(),
    pois: new Set(),
    recipes: new Set(),
    syncedPois: new Set(),
  };
}

export function expandRecipeIngredients(recipeNames, observedRecipes = {}) {
  const expanded = new Set();
  const visited = new Set();
  function walk(name) {
    if (!name || visited.has(name)) return;
    visited.add(name);
    const live = observedRecipes?.[name];
    if (live && Array.isArray(live.ingredients) && live.ingredients.length) {
      for (const ing of live.ingredients) {
        if (typeof ing?.prefab !== 'string') continue;
        expanded.add(ing.prefab);
        if (observedRecipes?.[ing.prefab] || STATIC_RECIPE_INGREDIENTS[ing.prefab]) {
          walk(ing.prefab);
        }
      }
      return;
    }
    const fallback = STATIC_RECIPE_INGREDIENTS[name];
    if (fallback) {
      for (const prefab of fallback) {
        expanded.add(prefab);
        if (observedRecipes?.[prefab] || STATIC_RECIPE_INGREDIENTS[prefab]) {
          walk(prefab);
        }
      }
    }
  }
  for (const name of recipeNames) walk(name);
  return [...expanded];
}

export function resolvePoiPrefabs(pois, shard) {
  const prefabs = new Set();
  for (const entry of pois) {
    if (typeof entry !== 'string' || !entry.trim()) continue;
    const raw = entry.trim().toLowerCase();
    const shards = shard ? [shard] : ['surface', 'caves'];
    let matched = false;
    for (const s of shards) {
      const spec = resolveFindPoiSpec(s, raw);
      if (spec?.prefabs?.length) {
        for (const p of spec.prefabs) prefabs.add(p);
        matched = true;
      }
    }
    if (!matched && /^[a-z0-9_]{1,128}$/.test(raw)) {
      prefabs.add(raw);
    }
  }
  return [...prefabs];
}

function collectActiveGoalInterests(snapshot) {
  const items = [];
  const recipes = [];
  const pois = [];
  const pushGoal = goal => {
    if (!goal || typeof goal !== 'object') return;
    if (goal.product) items.push(goal.product);
    if (goal.recipe) recipes.push(goal.recipe);
    if (goal.type === 'science_and_backpack') recipes.push('researchlab', 'backpack');
    if (goal.type === 'find_poi' && goal.target) pois.push(goal.target);
    if (goal.type === 'scout' && goal.prefab) pois.push(goal.prefab);
  };
  pushGoal(snapshot.active_task?.goal);
  for (const m of list(snapshot.active_play?.milestones)) {
    if (m.status !== 'succeeded') pushGoal(m.goal);
  }
  return { items, recipes, pois };
}

function summarizeEquippedSlot(item) {
  if (!item || !item.prefab) return null;
  const out = { prefab: item.prefab };
  if (item.item_id != null) out.id = String(item.item_id);
  const pct = Number.isFinite(item.percent) ? item.percent : item.perish_percent;
  if (Number.isFinite(pct)) out.pct = round2(pct);
  if (Number.isFinite(item.weapon_damage)) out.dmg = round1(item.weapon_damage);
  return out;
}

function summarizeInventory(inv) {
  if (!inv) return null;
  const counts = {};
  for (const [k, v] of Object.entries(inv.counts ?? {})) {
    if (Number(v) > 0) counts[k] = v;
  }
  const bpCounts = {};
  let bpTotal = 0;
  for (const item of list(inv.items)) {
    if (item.location === 'backpack' && item.prefab) {
      const c = item.count ?? 1;
      bpCounts[item.prefab] = (bpCounts[item.prefab] ?? 0) + c;
      bpTotal += c;
    }
  }
  const beard = inv.beard ? {
    counts: Object.fromEntries(Object.entries(inv.beard.counts ?? {}).filter(([, v]) => Number(v) > 0)),
    ...(Number.isInteger(inv.beard.slots) ? { slots: inv.beard.slots } : {}),
    ...(Number.isInteger(inv.beard.free_slots) ? { free_slots: inv.beard.free_slots } : {}),
    ...(Array.isArray(inv.beard.items) ? {
      items: inv.beard.items.map(i => ({
        prefab: i.prefab,
        id: i.item_id != null ? String(i.item_id) : undefined,
        count: i.count ?? 1,
      })),
    } : {}),
  } : null;
  return {
    ...(Number.isInteger(inv.free_slots) ? { free_slots: inv.free_slots } : {}),
    ...(Number.isInteger(inv.main_free_slots) ? { main_free_slots: inv.main_free_slots } : {}),
    ...(typeof inv.full === 'boolean' ? { full: inv.full } : {}),
    counts,
    ...(bpTotal > 0 ? { backpack: bpCounts } : {}),
    ...(beard ? { beard } : {}),
  };
}

function summarizeLights(obs, origin) {
  const carried = [];
  for (const item of list(obs.inventory?.items)) {
    if (!item?.prefab || !LIGHT_GEAR_PREFABS.has(item.prefab)) continue;
    carried.push({
      prefab: item.prefab,
      ...(item.item_id != null ? { id: String(item.item_id) } : {}),
      ...(Number.isFinite(item.percent) ? { pct: round2(item.percent) } : {}),
      ...(item.location === 'equipped' ? { eq: true } : {}),
    });
  }
  // Ensure equipped light items not duplicated in inventory.items are still shown
  const seenIds = new Set(carried.map(c => c.id).filter(Boolean));
  for (const eq of Object.values(obs.inventory?.equipped ?? {})) {
    if (!eq?.prefab || !LIGHT_GEAR_PREFABS.has(eq.prefab)) continue;
    const id = eq.item_id != null ? String(eq.item_id) : null;
    if (id && seenIds.has(id)) continue;
    carried.push({
      prefab: eq.prefab,
      ...(id ? { id } : {}),
      ...(Number.isFinite(eq.percent) ? { pct: round2(eq.percent) } : {}),
      eq: true,
    });
  }
  const ground = list(obs.lights)
    .filter(l => validPoint(l) && Number(l.radius) > 0)
    .map(l => ({
      prefab: l.prefab,
      ...(l.target_id != null ? { id: String(l.target_id) } : {}),
      r: round1(l.radius),
      ...relativePolar(origin, l),
    }))
    .sort((a, b) => (a.dist ?? 999) - (b.dist ?? 999))
    .slice(0, 6);
  return { carried, ...(ground.length ? { ground } : {}) };
}

function summarizeMatches(obs, origin, wantedSet) {
  if (!wantedSet.size || !validPoint(origin)) return [];
  const byId = new Map();
  const consider = (ent, explicitAction = null) => {
    if (!ent || !ent.prefab || !validPoint(ent)) return;
    const id = ent.target_id != null ? String(ent.target_id) : `${ent.prefab}:${Math.round(ent.x)},${Math.round(ent.z)}`;
    const possible = new Set();
    if (wantedSet.has(ent.prefab)) possible.add(ent.prefab);
    if (ent.product && wantedSet.has(ent.product)) possible.add(ent.product);
    for (const p of list(ent.products)) {
      if (wantedSet.has(p)) possible.add(p);
    }
    for (const p of list(SOURCE_YIELDS[ent.prefab])) {
      if (wantedSet.has(p)) possible.add(p);
    }
    if (!possible.size) return;
    const { dir, dist } = relativePolar(origin, ent);
    const existing = byId.get(id);
    if (existing) {
      for (const y of possible) {
        if (!existing.yields.includes(y)) existing.yields.push(y);
      }
      return;
    }
    byId.set(id, {
      prefab: ent.prefab,
      id,
      yields: [...possible],
      ...(explicitAction || ent.action ? { action: explicitAction ?? ent.action } : {}),
      dir,
      dist,
    });
  };

  for (const t of list(obs.targets)) consider(t);
  for (const s of list(obs.structures)) consider(s);
  for (const m of list(obs.mobs)) {
    if (!m.dead) consider(m, m.attackable ? 'ATTACK' : null);
  }
  for (const w of list(obs.watched_pois)) consider(w);

  return [...byId.values()]
    .sort((a, b) => (a.dist ?? 999) - (b.dist ?? 999) || a.id.localeCompare(b.id))
    .slice(0, 16);
}

function threatState(ent) {
  if (ent.prefab === 'minotaur') return ent.guardian_approach ? 'ag_approach' : (ent.attacking ? 'ag_attacking' : 'ag_visible');
  if (ent.attacking) return 'attacking';
  if (ent.targeting_player) return 'targeting';
  if (ent.werepig) return 'werepig';
  if (ent.frankenpig) return 'frankenpig';
  if (ent.nightmare_corrupted) return 'nightmare';
  if (ent.hazard === 'aggressive_species') return 'aggressive';
  return 'hostile';
}

function summarizeThreats(obs, origin) {
  if (!validPoint(origin)) return [];
  const byId = new Map();
  const add = ent => {
    if (!ent || !ent.prefab || ent.dead === true || !validPoint(ent)) return;
    const id = ent.target_id != null ? String(ent.target_id) : `${ent.prefab}:${Math.round(ent.x)},${Math.round(ent.z)}`;
    const { dir, dist } = relativePolar(origin, ent);
    const entry = { prefab: ent.prefab, id, state: threatState(ent), dir, dist };
    if (!byId.has(id) || ent.prefab === 'minotaur' || ent.attacking || ent.targeting_player) {
      byId.set(id, entry);
    }
  };
  for (const t of list(obs.threats)) add(t);
  for (const m of list(obs.mobs)) {
    if (m.prefab === 'minotaur' || m.targeting_player || m.attacking || m.hostile) add(m);
  }
  return [...byId.values()]
    .sort((a, b) => Number(b.prefab === 'minotaur') - Number(a.prefab === 'minotaur') || (a.dist ?? 999) - (b.dist ?? 999))
    .slice(0, 12);
}

function summarizePois(obs, origin, interestPoiPrefabs) {
  if (!validPoint(origin)) return [];
  const byId = new Map();
  const watchedSet = new Set([...interestPoiPrefabs, ...list(obs.poi_watch)]);
  const add = (ent, force = false) => {
    if (!ent || !ent.prefab || !validPoint(ent)) return;
    if (!force && !KEY_POI_STRUCTURES.has(ent.prefab) && !watchedSet.has(ent.prefab)) return;
    const id = ent.target_id != null ? String(ent.target_id) : `${ent.prefab}:${Math.round(ent.x)},${Math.round(ent.z)}`;
    if (byId.has(id)) return;
    const { dir, dist } = relativePolar(origin, ent);
    byId.set(id, {
      prefab: ent.prefab,
      id,
      dir,
      dist,
      ...(ent.travel_available === true ? { travel: true } : {}),
      ...(ent.opened === true ? { opened: true } : {}),
    });
  };
  for (const w of list(obs.watched_pois)) add(w, true);
  for (const s of list(obs.structures)) add(s, false);
  return [...byId.values()]
    .sort((a, b) => (a.dist ?? 999) - (b.dist ?? 999) || a.id.localeCompare(b.id))
    .slice(0, 16);
}

function summarizeBiomes(obs, origin) {
  const curType = obs.terrain?.terrain_type ?? obs.terrain?.terrain_class ?? null;
  if (!validPoint(origin)) return curType ? { current: curType, nearby: [] } : null;
  const bestByBiome = new Map();
  for (const s of list(obs.map_samples)) {
    if (!validPoint(s) || s.passable === false) continue;
    const label = s.terrain_type ?? s.terrain_class;
    if (!label || label === 'IMPASSABLE' || label === curType) continue;
    const { dir, dist } = relativePolar(origin, s);
    const prev = bestByBiome.get(label);
    if (!prev || dist < prev.dist) {
      bestByBiome.set(label, { biome: label, dir, dist });
    }
  }
  const nearby = [...bestByBiome.values()].sort((a, b) => a.dist - b.dist).slice(0, 8);
  return {
    current: curType,
    ...(obs.terrain?.road ? { road: true } : {}),
    nearby,
  };
}

function summarizeMapGuidance(bridge, obs, origin) {
  const worldKey = bridge?.tasks?.navigationKey;
  const predictor = bridge?.tasks?.mapPredictor;
  // 1. Prefer map-dev's explicit getLastSummary(worldKey?) hook when available
  if (typeof predictor?.getLastSummary === 'function') {
    const raw = predictor.getLastSummary(worldKey);
    if (raw) return raw;
  }
  // 2. Gracefully read cached predictions from MapPredictorClient.cache
  if (predictor?.cache instanceof Map && worldKey) {
    let newest = null;
    for (const [slot, entry] of predictor.cache.entries()) {
      if (!slot.startsWith(`${worldKey}|`) || !entry?.prediction) continue;
      if (!newest || (entry.at ?? 0) > (newest.at ?? 0)) {
        newest = { target: slot.slice(worldKey.length + 1), ...entry };
      }
    }
    if (newest?.prediction) {
      const pred = newest.prediction;
      const frontiers = list(pred.ranked_frontiers).slice(0, 5).map(f => ({
        ...relativePolar(origin, f),
        x: round1(f.x),
        z: round1(f.z),
        ...(Number.isFinite(f.score) ? { score: round2(f.score) } : {}),
        ...(Number.isFinite(f.walk_tiles) ? { walk_tiles: f.walk_tiles } : {}),
        ...(Number.isFinite(f.backtrack_risk) ? { backtrack_risk: round2(f.backtrack_risk) } : {}),
        ...(f.branch_id != null ? { branch_id: f.branch_id } : {}),
        ...(typeof f.rationale === 'string' ? { rationale: f.rationale } : {}),
      }));
      return {
        target: newest.target,
        ...(Number.isFinite(pred.max_fog_prob) ? { max_prob: round2(pred.max_fog_prob) } : {}),
        frontiers,
      };
    }
  }
  // 3. Fallback to active map_oracle HUD state if present
  const oracle = obs.map_oracle;
  if (oracle?.selected_target) {
    const best = oracle.best_guidance_point;
    return {
      target: oracle.selected_target,
      backend: oracle.backend,
      ...(validPoint(best) ? { best: { ...relativePolar(origin, best), x: round1(best.x), z: round1(best.z) } } : {}),
    };
  }
  return null;
}

function summarizeWatchedRecipes(recipeNames, obs) {
  if (!recipeNames.length || !obs.recipes) return [];
  const counts = obs.inventory?.counts ?? {};
  const out = [];
  for (const name of recipeNames) {
    const r = obs.recipes[name];
    if (!r) {
      out.push({ recipe: name, observed: false });
      continue;
    }
    const missing = list(r.ingredients)
      .map(i => ({ prefab: i.prefab, need: Math.max(0, i.amount - (counts[i.prefab] ?? 0)) }))
      .filter(i => i.need > 0);
    out.push({
      recipe: name,
      can_build: Boolean(r.can_build),
      ...(r.buffered ? { buffered: true } : {}),
      ...(r.needs_prototyper ? { needs_prototyper: true } : {}),
      ...(missing.length ? { missing } : {}),
    });
  }
  return out.slice(0, 12);
}

function summarizeCombatReceipt(rec) {
  if (!rec || typeof rec !== 'object') return null;
  return {
    receipt_seq: rec.receipt_seq,
    outcome: rec.outcome,
    reason: rec.handoff_reason ?? rec.end_reason ?? rec.reason ?? null,
    ...(Number.isFinite(rec.damage_taken) ? { dmg: rec.damage_taken } : {}),
    ...(Number.isFinite(rec.hits_taken) ? { hits: rec.hits_taken } : {}),
    ...(Array.isArray(rec.kills_observed) && rec.kills_observed.length ? { kills: rec.kills_observed.map(k => k.prefab ?? k) } : {}),
    ...(rec.displaced_backpack_id ? { displaced_backpack_id: String(rec.displaced_backpack_id) } : {}),
    ...(Array.isArray(rec.dropped_light) && rec.dropped_light.length ? { dropped_light: rec.dropped_light.length } : {}),
    ...(rec.ground_lantern_id ? { ground_lantern_id: String(rec.ground_lantern_id) } : {}),
  };
}

function summarizeRlReceipt(rec) {
  if (!rec || typeof rec !== 'object') return null;
  return {
    receipt_seq: rec.receipt_seq,
    outcome: rec.outcome,
    reason: rec.reason ?? null,
    ...(Number.isFinite(rec.elapsed_s) ? { elapsed_s: round1(rec.elapsed_s) } : {}),
    ...(Number.isFinite(rec.hits_taken) ? { hits: rec.hits_taken } : {}),
    ...(Number.isFinite(rec.damage_taken) ? { dmg: rec.damage_taken } : {}),
    ...(rec.chest_id != null ? { chest_id: String(rec.chest_id) } : {}),
    ...(rec.overlap_prefab ? { overlap: rec.overlap_prefab } : {}),
  };
}

export function summarizeSnapshot(bridge, snapshot, { rawLogs = 0 } = {}) {
  const obs = snapshot.observation ?? {};
  const player = obs.player ?? null;
  const world = obs.world ?? null;
  const origin = validPoint(player) ? { x: player.x, z: player.z } : null;
  const shard = world?.shard ?? null;

  const interestsState = bridge?.interests ?? createInterests();
  const goalInterests = collectActiveGoalInterests(snapshot);
  const explicitItems = [...interestsState.items];
  const explicitPois = [...interestsState.pois];
  const explicitRecipes = [...interestsState.recipes];
  const allRecipes = [...new Set([...explicitRecipes, ...goalInterests.recipes])];
  const expandedRecipeItems = expandRecipeIngredients(allRecipes, obs.recipes);
  const wantedItems = [...new Set([...explicitItems, ...goalInterests.items, ...expandedRecipeItems])];
  const effectiveWanted = new Set(wantedItems.length ? wantedItems : DEFAULT_INTEREST_ITEMS);
  const interestPoiPrefabs = resolvePoiPrefabs([...explicitPois, ...goalInterests.pois], shard);

  const activeTask = snapshot.active_task ? {
    id: snapshot.active_task.id,
    goal: snapshot.active_task.goal,
    status: snapshot.active_task.status,
    reason: snapshot.active_task.reason,
    ...(snapshot.active_task.failure_kind ? { failure_kind: snapshot.active_task.failure_kind } : {}),
    ...(snapshot.active_task.guardian_sighted ? { guardian_sighted: snapshot.active_task.guardian_sighted } : {}),
    ...(snapshot.active_task.labyrinth_contact ? { labyrinth_contact: snapshot.active_task.labyrinth_contact } : {}),
    ...(snapshot.active_task.handoff_ready ? { handoff_ready: true } : {}),
    ...(snapshot.active_task.next_goal_hint ? { next_goal_hint: snapshot.active_task.next_goal_hint } : {}),
  } : null;

  const activePlay = snapshot.active_play ? {
    id: snapshot.active_play.id,
    status: snapshot.active_play.status,
    phase: snapshot.active_play.phase,
    reason: snapshot.active_play.reason,
    milestone: snapshot.active_play.milestones?.find(m => m.status === 'running' || m.status === 'blocked')?.id ?? null,
    done: snapshot.active_play.milestones?.filter(m => m.status === 'succeeded').length ?? 0,
    total: snapshot.active_play.milestones?.length ?? 0,
  } : null;

  const summary = {
    summary: true,
    connected: snapshot.connected,
    age_ms: snapshot.age_ms,
    session: snapshot.session,
    observation_seq: snapshot.observation_seq,
    lifecycle: snapshot.lifecycle,
    ...(snapshot.runtime_build ? { runtime_build: snapshot.runtime_build } : {}),
    viewer_map_enabled: snapshot.viewer_map_enabled,
    viewer_camera_enabled: snapshot.viewer_camera_enabled,
    demo_record: snapshot.demo_record,
    autonomy: {
      state: snapshot.autonomy?.state ?? 'idle',
      owner_id: snapshot.autonomy?.owner_id ?? null,
      intent: snapshot.autonomy?.intent ?? 'release',
      keep_defense: Boolean(snapshot.autonomy?.keep_defense),
    },
    active_action: snapshot.active_action,
    active_task: activeTask,
    active_play: activePlay,
  };

  if (obs.observation_failed) summary.observation_failed = true;
  if (obs.last_error) summary.last_error = obs.last_error;

  if ((snapshot.lifecycle === 'in_game' || snapshot.lifecycle === 'ghost') && player) {
    summary.vitals = {
      ...(world?.day != null ? { day: world.day } : {}),
      ...(world?.phase ? { phase: world.phase } : {}),
      ...(world?.cave_phase ? { cave_phase: world.cave_phase } : {}),
      ...(world?.nightmare_phase ? { nightmare_phase: world.nightmare_phase } : {}),
      ...(world?.season ? { season: world.season } : {}),
      ...(shard ? { shard } : {}),
      ...(Number.isFinite(world?.time_to_night) ? { to_night_s: Math.round(world.time_to_night) } : {}),
      ...(origin ? { pos: { x: round1(origin.x), z: round1(origin.z) } } : {}),
      hp: round1(player.health?.current),
      hunger: round1(player.hunger?.current),
      sanity: round1(player.sanity?.current),
      in_light: player.in_light ?? null,
      moving: Boolean(player.moving),
      busy: Boolean(player.busy),
      ...(player.working ? { working: true } : {}),
      ...(player.attacking ? { attacking: true } : {}),
      controls: player.controls_enabled !== false,
      lag_comp: Boolean(player.movement_prediction),
    };

    const eq = obs.inventory?.equipped ?? {};
    summary.gear = {
      head: summarizeEquippedSlot(eq.head),
      body: summarizeEquippedSlot(eq.body),
      hands: summarizeEquippedSlot(eq.hands),
    };

    summary.light = summarizeLights(obs, origin);
    summary.inv = summarizeInventory(obs.inventory);

    const rlReceipt = summarizeRlReceipt(obs.rl_policy?.last_receipt ?? snapshot.last_rl_policy_receipt);
    const combatReceipt = summarizeCombatReceipt(obs.combat_rl?.last_receipt ?? snapshot.last_combat_rl_receipt);
    const nrlPol = obs.native_rl?.last_rl_policy;
    summary.combat = {
      active: Boolean(snapshot.combat_mode?.active || obs.combat_rl?.active || snapshot.native_rl_mode?.active || obs.native_rl?.active),
      backend: snapshot.native_rl_mode?.active ? (snapshot.native_rl_mode.backend ?? 'lua') : (snapshot.combat_mode?.backend ?? 'lua'),
      mode: snapshot.combat_mode?.mode ?? 'defend_only',
      ambush: Boolean(snapshot.combat_mode?.ambush_armed || obs.combat_rl?.ambush_armed),
      native_rl: {
        active: Boolean(snapshot.native_rl_mode?.active || obs.native_rl?.active),
        backend: obs.native_rl?.backend ?? snapshot.native_rl_mode?.backend ?? 'http',
        specialist: obs.native_rl?.specialist ?? snapshot.native_rl_mode?.specialist ?? 'auto',
        task_mode: obs.native_rl?.task_mode ?? snapshot.native_rl_mode?.task_mode ?? 3,
        ...(nrlPol ? {
          risk: {
            p_win: nrlPol.p_win,
            p_death_5s: nrlPol.p_death_5s,
            expected_dmg_5s: nrlPol.expected_dmg_5s,
          },
        } : {}),
      },
      rl_policy: {
        active: Boolean(snapshot.rl_policy?.active || obs.rl_policy?.active),
        backend: snapshot.rl_policy?.backend ?? 'lua',
        ...(rlReceipt ? { last_receipt: rlReceipt } : {}),
      },
      ...(combatReceipt ? { last_receipt: combatReceipt } : {}),
      ...(obs.local_control?.revoked_reason ? { revoked: obs.local_control.revoked_reason } : {}),
    };

    summary.matches = summarizeMatches(obs, origin, effectiveWanted);
    summary.threats = summarizeThreats(obs, origin);
    summary.pois = summarizePois(obs, origin, interestPoiPrefabs);

    if (Array.isArray(obs.medallion_markers) && obs.medallion_markers.length && origin) {
      summary.medallion = obs.medallion_markers.slice(0, 4).map(m => ({
        ...relativePolar(origin, m),
        x: round1(m.x),
        z: round1(m.z),
      }));
    }

    const biomes = summarizeBiomes(obs, origin);
    if (biomes) summary.biomes = biomes;

    const guidance = summarizeMapGuidance(bridge, obs, origin);
    if (guidance) summary.map_guidance = guidance;

    const watchedRecipes = summarizeWatchedRecipes(allRecipes, obs);
    if (watchedRecipes.length) summary.recipes = watchedRecipes;
  }

  summary.interests = {
    items: explicitItems,
    pois: explicitPois,
    recipes: explicitRecipes,
    expanded_items: wantedItems,
  };

  if (rawLogs > 0 && typeof bridge?.recentTrace === 'function') {
    summary.raw_logs = bridge.recentTrace(rawLogs);
  }

  return summary;
}
