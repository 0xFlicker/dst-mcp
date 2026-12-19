import { crossesCollider, stationRoute } from './station-route.mjs';
import { searchSector, worldNavigationKey } from './navigation.mjs';

const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const point = p => Number.isFinite(p?.x) && Number.isFinite(p?.z);
const list = value => Array.isArray(value) ? value : [];
const bulbYields = { flower_cave_triple: 3, flower_cave_double: 2 };
export const bulbYield = target => bulbYields[target.prefab] ?? target.count ?? 1;
const lightFlower = site => ['flower_cave', 'flower_cave_double', 'flower_cave_triple'].includes(site.prefab);
const isMud = p => p.terrain_type === 'MUD' || p.terrain_class === 'mud';
const isBrick = p => /^BRICK(?:_GLOW)?$/.test(p?.terrain_type);
const isTiled = p => /^(TILES|TRIM)(?:_GLOW)?$/.test(p.terrain_type);

export const caveScouts = {
  lichen: { sighting: 'Wilson sees a rooted cave lichen plant.', search: 'Look for cave lichen along witnessed mud and the boundary between light flowers and stalagmites.' },
  monkeybarrel: { sighting: 'Wilson sees a Splumonkey Pod.', search: 'Look beyond the lichen for a Splumonkey village.' },
  dropperweb: { sighting: 'Wilson sees a Dangling Depth Dweller web.', search: 'Look for brick through mud near light flowers and scout the bridges for hanging webs.' },
};

export function caveScoutSighting(observation, goal) {
  if (goal?.type !== 'scout' || !Object.hasOwn(caveScouts, goal.prefab) || observation.world?.shard !== 'caves' || !point(observation.player)) return null;
  const site = [...list(observation.structures), ...list(observation.targets)].find(s => s.prefab === goal.prefab
    && s.target_id && point(s) && distance(s, observation.player) <= 35);
  return site ? { status: 'succeeded', reason: caveScouts[goal.prefab].sighting,
    target: { prefab: site.prefab, target_id: String(site.target_id), x: site.x, z: site.z } } : null;
}

// The Labyrinth entrance is paved with BRICK, which has no road flag.
// A nearby patch of mud and bulbs helps distinguish it from the other Ruins
// rooms. A glimpse across a gap is a bearing only, never a route or a sighting.
function bridgeInterest(observation, navigation, landmarks) {
  const solid = p => point(p) && p.passable !== false && !p.overhang;
  const survey = [observation.terrain, ...list(observation.map_samples)].filter(solid);
  const nearRuins = survey.some(isTiled);
  const onBrick = isBrick(observation.terrain);
  const mudSamples = [...survey, ...list(navigation?.coverage).filter(solid)].filter(isMud);
  const flowers = landmarks.filter(lightFlower);
  const near = (sites, p, range) => sites.some(s => (s.x - p.x) ** 2 + (s.z - p.z) ** 2 <= range ** 2);
  return candidate => {
    // Once on brick, don't let the entrance bonus pull Wilson back to the
    // last mud bank. Favor fresh survey leads over a distant remembered fork.
    const approaching = !onBrick && distance(observation.player, candidate) <= 48.001;
    if (isTiled(candidate)) return 42;
    if (isBrick(candidate)) {
      if (!approaching || !near(mudSamples, candidate, 20)) return 42;
      return 60 + (near(flowers, candidate, 24) ? 12 : 0);
    }
    if (isMud(candidate)) return 30 + (approaching && nearRuins ? 16 : 0)
      + (approaching && near(flowers, candidate, 24) ? 6 : 0);
    return 0;
  };
}

export function caveSearchInterest(observation, navigation, prefab) {
  const landmarks = [...list(observation.structures), ...list(navigation?.structures)].filter(point);
  const lichen = landmarks.filter(s => s.prefab === 'lichen');
  const origin = observation.player;
  // Bias only the local survey, never a remote return route. A short
  // rocky causeway can be the only way forward out of the lichen.
  const prior = list(navigation?.nodes).findLast(n => point(n) && distance(n, origin) > 10);
  const approach = prior && distance(prior, origin);
  const bridge = lichen.some(p => distance(origin, p) <= 48)
    || observation.terrain?.terrain_type === 'ROCKY' && !list(observation.fog_frontiers).some(isMud);
  const podInterest = p => (isMud(p) ? 32 : 0) + (distance(origin, p) > 48 ? 0 : Math.max(0,
    24 - lichen.reduce((min, site) => Math.min(min, distance(site, p)), Infinity) / 3));
  function direction(p) {
    if (prefab === 'lichen' || !Number.isFinite(p.heading_x) || p.terrain_type === 'IMPASSABLE') return 0;
    const gap = distance(p, origin);
    if (gap < 3 || gap > 48) return 0;
    const forward = prior && approach < 20 ? ((origin.x - prior.x) * (p.x - origin.x)
      + (origin.z - prior.z) * (p.z - origin.z)) / (gap * approach) : 0;
    return 12 * forward + (bridge && p.terrain_type === 'ROCKY' ? 40 : 0);
  }
  const score = prefab === 'lichen' ? lichenSearchInterest(observation, navigation)
    : prefab === 'monkeybarrel' ? podInterest : bridgeInterest(observation, navigation, landmarks);
  const searches = list(navigation?.searched).filter(s => s.need === prefab && point(s));
  const scores = new Map();
  return candidate => {
    if (scores.has(candidate)) return scores.get(candidate);
    // The explorer prices completed searches in the same 16-unit sector.
    // A fork can straddle a sector boundary. Fade the strongest adjacent
    // penalty with distance so the other exits remain worth inspecting.
    const sector = searchSector(candidate);
    let penalty = 0;
    for (const s of searches) {
      if (s.sector !== sector) penalty = Math.max(penalty, 18 * s.visits * (1 - distance(candidate, s) / 16));
    }
    const value = score(candidate) + direction(candidate) - penalty;
    scores.set(candidate, value);
    return value;
  };
}

// Rank destinations already supplied by the visible survey or the walked graph.
// Nothing here creates a movement edge or declares the ruins discovered.
export function lichenSearchInterest(observation, navigation) {
  const origin = observation.player;
  const landmarks = [...list(observation.structures), ...list(navigation?.structures)].filter(point);
  function localGroup(predicate) {
    const sites = landmarks.filter(predicate).sort((a, b) => distance(a, origin) - distance(b, origin));
    const group = [];
    for (const site of sites) {
      if (distance(site, sites[0]) <= 36 && !group.some(other => distance(site, other) < 0.5)) group.push(site);
    }
    return group;
  }
  const flowers = localGroup(lightFlower);
  const rocks = localGroup(s => /^stalagmite(?:_tall)?(?:_full|_med|_low)?$/.test(s.prefab));
  const chain = localGroup(s => s.prefab === 'daywalker_pillar')[0];
  // A tree can be visible for a moment across a chasm at the edge of
  // the Wilds. Favor a nearby survey in that direction until we visit it.
  const trees = [...list(observation.targets), ...list(navigation?.resources)].filter(t =>
    t.prefab === 'cave_banana_tree' && point(t) && distance(origin, t) <= 48
    && !list(navigation?.nodes).some(n => point(n) && distance(n, t) < 12));
  const center = group => ({ x: group.reduce((sum, p) => sum + p.x, 0) / group.length,
    z: group.reduce((sum, p) => sum + p.z, 0) / group.length });
  let boundary;
  if (flowers.length && rocks.length) {
    const a = center(flowers), b = center(rocks), separation = distance(a, b);
    if (separation >= 4 && separation <= 60) {
      const nx = (b.x - a.x) / separation, nz = (b.z - a.z) / separation;
      const spread = (group, mean) => Math.sqrt(group.reduce((sum, p) =>
        sum + ((p.x - mean.x) * nx + (p.z - mean.z) * nz) ** 2, 0) / group.length);
      const confidence = Math.min(1, flowers.length / 3, rocks.length / 3)
        * Math.max(0, 1 - (spread(flowers, a) + spread(rocks, b)) / separation);
      boundary = { x: (a.x + b.x) / 2, z: (a.z + b.z) / 2, nx, nz, confidence };
    }
  }
  return candidate => {
    const fungus = candidate.terrain_type?.startsWith('FUNGUS') || candidate.terrain_class === 'fungus';
    let score = isMud(candidate) ? 48 : fungus ? 14 : 0;
    if (chain) score += Math.max(0, 24 - distance(candidate, chain) / 2);
    if (trees.length && isMud(candidate) && distance(candidate, origin) <= 48) {
      const gap = trees.reduce((closest, tree) => Math.min(closest, distance(tree, candidate)), Infinity);
      score += Math.max(0, 36 - gap);
    }
    if (boundary) {
      // Both ends of the boundary are hypotheses. The vector between the
      // opposing landmarks is its normal, not the direction to follow.
      const dx = candidate.x - boundary.x, dz = candidate.z - boundary.z;
      const across = Math.abs(dx * boundary.nx + dz * boundary.nz);
      const beyondSightings = Math.max(0, Math.hypot(dx, dz) - 36);
      score += boundary.confidence * Math.max(0, 30 - 2 * across - beyondSightings / 2);
    }
    return score;
  };
}

export function witnessedStairs(observation, navigation) {
  const key = worldNavigationKey(observation.world);
  if (!point(observation.player) || observation.world?.shard !== 'caves' || !key) return null;
  const site = list(observation.structures).find(s => s.prefab === 'cave_exit' && s.map_visible === true
    && point(s) && distance(s, observation.player) <= 10
    && list(navigation?.cave_links).some(link => link.caves.world_key === key && distance(link.caves, s) < 0.5));
  return site ? { prefab: site.prefab, x: site.x, z: site.z, world_key: key } : null;
}

export function forageNearStairs(observation, goal, memory, targets, unsafe, command, returnReason) {
  const stairs = memory.forage_stairs, origin = observation.player;
  if (!stairs || stairs.world_key !== worldNavigationKey(observation.world)) return { status: 'blocked', reason: 'Start this outing beside the marked arrival stairs.' };
  const radius = goal.radius ?? 48;
  const held = observation.inventory?.counts?.[goal.product] ?? 0;
  const full = held >= goal.count;
  const atStairs = distance(origin, stairs) <= 9 && list(observation.structures).some(s => s.prefab === 'cave_exit'
    && s.travel_available === true && s.map_visible === true && point(s) && distance(s, stairs) < 0.5);
  if (!full && !returnReason && !memory.returning_to_stairs) {
    const sources = targets.filter(t => ['PICK', 'PICKUP'].includes(t.action) && t.product === goal.product && point(t)
      && t.approach?.reachable === true && distance(t, stairs) <= radius);
    if (goal.product === 'lightbulb') sources.sort((a, b) => bulbYield(b) - bulbYield(a));
    const [source] = sources;
    if (source) return command('harvest', { target_id: String(source.target_id) }, `Forage ${goal.product} near the marked stairs.`);
    // Native rays certify each short outbound segment. Revisit only on the return leg.
    const candidate = list(observation.exploration_points).filter(p => point(p) && p.passable !== false
      && distance(p, stairs) <= radius && distance(p, origin) >= 5 && distance(p, origin) <= 12.01
      && !list(memory.visited).some(v => distance(v, p) < 7) && !list(memory.failed_moves).some(v => distance(v, p) < 3)
      && !crossesCollider(list(observation.obstacles), origin, p) && !unsafe(origin, p))
      .sort((a, b) => distance(a, stairs) - distance(b, stairs))[0];
    if (candidate) return command('move_to', { x: candidate.x, z: candidate.z }, 'Survey another reachable patch within the stair search radius.');
  }
  if (atStairs) return { status: full ? 'succeeded' : 'blocked', reason: full
    ? `Returned to the marked stairs with ${held} ${goal.product}.`
    : `Returned to the marked stairs with ${held} of ${goal.count} ${goal.product}. ${returnReason ?? 'The nearby search is exhausted.'}` };
  const route = stationRoute(memory.navigation, observation, stairs, { failedMoves: memory.failed_moves, unsafe });
  if (!route) return { status: 'blocked', reason: 'The recorded stairs have no currently verified return leg.' };
  return command('move_to', { x: route.x, z: route.z }, 'Retrace observed ground to the same marked cave stairs.',
    { returning_to_stairs: true, navigation: route });
}
