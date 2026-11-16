// Session-local player memory. Edges come only from consecutive observed player
// positions; a remembered resource is a place to look again, never an action ID.
const list = value => Array.isArray(value) ? value : [];
const valid = point => Number.isFinite(point?.x) && Number.isFinite(point?.z);
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const point = ({ x, z }) => ({ x, z });
const terrain = value => ({
  ...(Number.isInteger(value?.tile) ? { tile: value.tile } : {}),
  ...(typeof value?.road === 'boolean' ? { road: value.road } : {}),
});
const resourceActions = new Set(['PICK', 'PICKUP', 'CHOP', 'MINE', 'DIG']);
const edgeKey = (a, b) => [a, b].sort((x, y) => x - y).join(':');

export function createNavigation() {
  return { nodes: [], edges: [], resources: [], structures: [], frontiers: [], last: null, next_id: 1, blocked: [] };
}

export function observeNavigation(memory, observation) {
  if (observation?.lifecycle !== 'in_game' || observation.observation_failed || !valid(observation.player)) return memory;
  const next = { ...memory, nodes: [...memory.nodes], edges: [...memory.edges] };
  const player = observation.player;
  const previous = next.nodes.find(node => node.id === next.last);
  let anchor = previous;
  if (!anchor || distance(anchor, player) >= 4) {
    anchor = next.nodes.find(node => distance(node, player) <= 1);
    if (!anchor) {
      anchor = { id: next.next_id++, ...point(player), ...terrain(observation.terrain) };
      next.nodes.push(anchor);
    }
    // A large discontinuity is not proof that the intervening terrain was walked.
    if (previous && previous.id !== anchor.id && distance(previous, player) <= 8) {
      const key = edgeKey(previous.id, anchor.id);
      if (!next.edges.some(edge => edge.key === key) && !next.blocked.includes(key)) {
        next.edges.push({ key, a: previous.id, b: anchor.id });
      }
    }
    next.last = anchor.id;
  }
  // Update only the actually sampled location. A nearby anchor can be on the
  // other side of a road or terrain boundary; do not label it by proximity.
  if (valid(observation.terrain) && distance(anchor, observation.terrain) < 0.1) {
    anchor = { ...anchor, ...terrain(observation.terrain) };
    next.nodes = next.nodes.map(node => node.id === anchor.id ? anchor : node);
  }
  next.nodes = next.nodes.slice(-1024);
  const ids = new Set(next.nodes.map(node => node.id));
  next.edges = next.edges.filter(edge => ids.has(edge.a) && ids.has(edge.b));
  next.blocked = next.blocked.filter(key => key.split(':').every(id => ids.has(Number(id))));

  const current = list(observation.targets).filter(target => valid(target) && resourceActions.has(target.action));
  const currentIds = new Set(current.map(target => String(target.target_id)));
  // Suppress a hint when a fresh look from its observer position does not find
  // it, even if the target was 35 units away. This is not proof of depletion;
  // it prevents endlessly returning to the same unsuccessful lookout.
  next.resources = memory.resources.filter(target => ids.has(target.anchor)
    && !currentIds.has(target.target_id) && distance(player, target) > 8
    && distance(next.nodes.find(node => node.id === target.anchor), player) > 2);
  for (const target of current) {
    next.resources.push({ ...point(target), target_id: String(target.target_id), prefab: target.prefab,
      products: [...new Set([target.product, ...list(target.products)].filter(Boolean))],
      action: target.action, required_tool: target.required_tool, anchor: anchor.id });
  }
  next.resources = next.resources.slice(-512);
  const structures = list(observation.structures).filter(valid);
  const structureIds = new Set(structures.map(target => String(target.target_id)));
  next.structures = memory.structures.filter(target => ids.has(target.anchor)
    && !structureIds.has(target.target_id) && distance(player, target) > 8
    && (target.prefab !== 'spiderden' || distance(next.nodes.find(node => node.id === target.anchor), player) > 2));
  for (const target of structures) {
    next.structures.push({ ...point(target), target_id: String(target.target_id), prefab: target.prefab, anchor: anchor.id });
  }
  next.structures = next.structures.slice(-32);
  // A frontier is a previously observed passable direction, attached to the
  // place from which it was seen. Return to that place before considering a
  // fresh local exploration action; never dispatch the stale hint directly.
  const currentFrontiers = list(observation.exploration_points).filter(candidate => valid(candidate)
    && distance(candidate, player) <= 35 && distance(candidate, player) >= 5);
  next.frontiers = memory.frontiers.filter(candidate => ids.has(candidate.anchor)
    && !currentFrontiers.some(current => distance(current, candidate) < 3)
    && !next.nodes.some(node => distance(node, candidate) < 6)
    && !(distance(next.nodes.find(node => node.id === candidate.anchor), player) <= 2
      && !currentFrontiers.some(current => distance(current, candidate) < 3)));
  for (const candidate of currentFrontiers) {
    if (!next.nodes.some(node => distance(node, candidate) < 6)) {
      next.frontiers.push({ ...point(candidate), ...terrain(candidate), anchor: anchor.id });
    }
  }
  next.frontiers = next.frontiers.slice(-512);
  return next;
}

export function forgetNavigationTarget(memory, targetId) {
  return { ...memory, resources: memory.resources.filter(target => target.target_id !== String(targetId)) };
}

export function blockNavigationEdge(memory, route) {
  if (!route?.edge) return memory;
  return { ...memory, edges: memory.edges.filter(edge => edge.key !== route.edge),
    blocked: [...new Set([...memory.blocked, route.edge])] };
}

/** Return one short witnessed segment. Caller screens current threats and runs
 * food/light guards on every fresh frame. No geometric long-distance shortcut. */
export function rememberedRoute(memory, player, anchorId) {
  if (!valid(player)) return null;
  const nodes = new Map(memory.nodes.map(node => [node.id, node]));
  const destination = nodes.get(anchorId);
  if (!destination || distance(destination, player) <= 2) return null;
  const start = [...nodes.values()].filter(node => distance(node, player) <= 4)
    .sort((a, b) => distance(a, player) - distance(b, player))[0];
  if (!start) return null;
  const parents = new Map([[start.id, null]]), queue = [start.id];
  for (let index = 0; index < queue.length && !parents.has(anchorId); index += 1) {
    const id = queue[index];
    for (const edge of memory.edges) {
      const neighbor = edge.a === id ? edge.b : edge.b === id ? edge.a : null;
      if (neighbor === null || parents.has(neighbor)) continue;
      parents.set(neighbor, id);
      queue.push(neighbor);
    }
  }
  if (!parents.has(anchorId)) return null;
  const path = [anchorId];
  while (parents.get(path[0]) !== null) path.unshift(parents.get(path[0]));
  // Return to the nearest recorded point before following its outgoing edge.
  if (distance(start, player) > 1) return { ...point(start), anchor: anchorId };
  const target = nodes.get(path[1]);
  return target ? { ...point(target), anchor: anchorId, edge: edgeKey(start.id, target.id) } : null;
}
