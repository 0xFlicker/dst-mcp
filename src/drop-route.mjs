import { crossesCollider } from './station-route.mjs';

const point = p => Number.isFinite(p?.x) && Number.isFinite(p?.z);
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const list = value => Array.isArray(value) ? value : [];

// Only the first segment is a movement order. From the new lookout the native
// pickup approach is sampled again, including visibility, terrain and colliders.
export function chooseDropApproach(observation, drops, visited = []) {
  const actor = observation.player;
  if (!point(actor) || !drops.length) return null;
  const ids = new Set(drops.map(d => d.target_id));
  const prefabs = new Set(drops.map(d => d.prefab));
  const targets = list(observation.targets).filter(t => t.action === 'PICKUP' && point(t)
    && t.target_id && (ids.has(t.target_id) || prefabs.has(t.prefab)));
  const obstacles = list(observation.obstacles);
  targets.sort((a, b) => Number(ids.has(b.target_id)) - Number(ids.has(a.target_id))
    || distance(actor, a) - distance(actor, b));
  const direct = targets.find(t => t.approach?.reachable === true && !crossesCollider(obstacles, actor, t));
  if (direct) return { verb: 'harvest', args: { target_id: direct.target_id } };
  const blocked = targets.map(target => ({ target, blockers: obstacles.filter(o => crossesCollider([o], actor, target)) }));

  const rays = list(observation.exploration_points).filter(p => point(p) && p.passable !== false);
  for (const corridor of list(observation.map_corridors)) {
    // A cached grid ray away from Wilson certifies no shortcut to its start.
    if (point(corridor) && distance(actor, corridor) < 0.001
      && Number.isFinite(corridor.to_x) && Number.isFinite(corridor.to_z)) {
      rays.push({ x: corridor.to_x, z: corridor.to_z });
    }
  }
  let best;
  for (const end of rays) {
    const length = distance(actor, end);
    if (length < 1.5) continue;
    for (const step of [2, 4, 6]) {
      const ratio = Math.min(step, length) / length;
      const next = { x: actor.x + (end.x - actor.x) * ratio, z: actor.z + (end.z - actor.z) * ratio };
      if (crossesCollider(obstacles, actor, next) || visited.some(p => distance(p, next) < 1.25)) continue;
      for (const { target, blockers } of blocked) {
        const clears = blockers.length > 0 && !crossesCollider(obstacles, next, target);
        const closer = distance(actor, target) - distance(next, target);
        // A short arc can move farther from the loot while gaining a better
        // angle on the blocking object. Compare bearings about that object.
        const angularGain = blockers.some(o => {
          const bearing = p => Math.atan2(p.z - o.z, p.x - o.x);
          const angle = p => Math.acos(Math.cos(bearing(p) - bearing(target)));
          return angle(actor) - angle(next) > 0.25;
        });
        if (!clears && !angularGain && closer < 0.75) continue;
        const rank = clears ? 0 : angularGain ? 1 : 2;
        const cost = distance(actor, next) + distance(next, target);
        if (!best || rank < best.rank || rank === best.rank && cost < best.cost) best = { rank, cost, next };
      }
      if (step >= length) break;
    }
  }
  return best ? { verb: 'move_to', args: best.next } : null;
}
