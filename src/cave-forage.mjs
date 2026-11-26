import { crossesCollider, stationRoute } from './station-route.mjs';
import { worldNavigationKey } from './navigation.mjs';

const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const point = p => Number.isFinite(p?.x) && Number.isFinite(p?.z);
const list = value => Array.isArray(value) ? value : [];
const bulbYields = { flower_cave_triple: 3, flower_cave_double: 2 };
export const bulbYield = target => bulbYields[target.prefab] ?? target.count ?? 1;

export const caveScouts = {
  lichen: { sighting: 'Wilson sees a rooted cave lichen plant.', search: 'Look for cave lichen along witnessed mud and the boundary between light flowers and stalagmites.' },
  monkeybarrel: { sighting: 'Wilson sees a Splumonkey Pod.', search: 'Look beyond the lichen for a Splumonkey village.' },
  dropperweb: { sighting: 'Wilson sees a Dangling Depth Dweller web.', search: 'Look beyond the village for the cobblestone road through the mud and the webbed bridges.' },
};

export function caveScoutSighting(observation, goal) {
  if (goal?.type !== 'scout' || !Object.hasOwn(caveScouts, goal.prefab) || observation.world?.shard !== 'caves' || !point(observation.player)) return null;
  const site = [...list(observation.structures), ...list(observation.targets)].find(s => s.prefab === goal.prefab
    && s.target_id && point(s) && distance(s, observation.player) <= 35);
  return site ? { status: 'succeeded', reason: caveScouts[goal.prefab].sighting,
    target: { prefab: site.prefab, target_id: String(site.target_id), x: site.x, z: site.z } } : null;
}

export function caveSearchInterest(observation, navigation, prefab) {
  if (prefab === 'lichen') return lichenSearchInterest(observation, navigation);
  const landmarks = [...list(observation.structures), ...list(navigation?.structures)].filter(point);
  const lichen = landmarks.filter(s => s.prefab === 'lichen');
  const pods = landmarks.filter(s => s.prefab === 'monkeybarrel');
  const nearest = (sites, p) => sites.reduce((min, site) => Math.min(min, distance(site, p)), Infinity);
  return candidate => {
    const mud = candidate.terrain_type === 'MUD' || candidate.terrain_class === 'mud';
    if (prefab === 'monkeybarrel') return (mud ? 32 : 0) + Math.max(0, 24 - nearest(lichen, candidate) / 3);
    const ruinsFloor = /^(BRICK|TILES|TRIM)(?:_GLOW)?$/.test(candidate.terrain_type);
    const road = candidate.road || candidate.terrain_type === 'ROAD';
    return (road ? 65 : 0) + (mud ? 30 : 0) + (ruinsFloor ? 42 : 0)
      + Math.max(0, 18 - nearest(pods, candidate) / 5);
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
  const flowers = localGroup(s => ['flower_cave', 'flower_cave_double', 'flower_cave_triple'].includes(s.prefab));
  const rocks = localGroup(s => /^stalagmite(?:_tall)?(?:_full|_med|_low)?$/.test(s.prefab));
  const chain = localGroup(s => s.prefab === 'daywalker_pillar')[0];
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
    const mud = candidate.terrain_type === 'MUD' || candidate.terrain_class === 'mud';
    const fungus = candidate.terrain_type?.startsWith('FUNGUS') || candidate.terrain_class === 'fungus';
    let score = mud ? 48 : fungus ? 14 : 0;
    if (chain) score += Math.max(0, 24 - distance(candidate, chain) / 2);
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
