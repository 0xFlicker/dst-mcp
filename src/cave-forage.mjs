import { crossesCollider, stationRoute } from './station-route.mjs';
import { worldNavigationKey } from './navigation.mjs';

const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const point = p => Number.isFinite(p?.x) && Number.isFinite(p?.z);
const list = value => Array.isArray(value) ? value : [];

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
    const source = targets.find(t => ['PICK', 'PICKUP'].includes(t.action) && t.product === goal.product && point(t)
      && t.approach?.reachable === true && distance(t, stairs) <= radius);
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
