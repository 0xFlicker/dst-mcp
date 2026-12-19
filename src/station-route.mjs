// A station is a durable destination. Only witnessed movement or contiguous
// client-checked land supplies route edges; isolated coverage cells do not.
import { activeSurfaceSpiderDens, guardSiteOnApproach, hazardAtLanding, readGridSurvey, mobileHazardOnApproach, searchSector, spiderDenOnApproach, walkedLookoutRoute } from './navigation.mjs';

const list = value => Array.isArray(value) ? value : [];
const valid = point => Number.isFinite(point?.x) && Number.isFinite(point?.z);
const point = ({ x, z }) => ({ x, z });
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const same = (a, b) => valid(a) && valid(b) && distance(a, b) < 0.001;
const key = p => `${Math.round(p.x * 1e6)}:${Math.round(p.z * 1e6)}`;
const cross = (ax, az, bx, bz) => ax * bz - az * bx;

// Match observeNavigation's 0.01u turn tolerance across the entire straight,
// including short joins inside move_to's 1u arrival radius.
function straightTrail(start, path, end) {
  const dx = path[end].x - start.x, dz = path[end].z - start.z;
  const tolerance = 0.01 * Math.hypot(dx, dz);
  for (let i = 0; i < end; i++) {
    const { x, z } = path[i];
    if (Math.abs(cross(dx, dz, x - start.x, z - start.z)) > tolerance) return false;
  }
  return true;
}

// Clearance includes Wilson's radius. Permit a step away from existing contact.
export function crossesCollider(obstacles, from, to) {
  const dx = to.x - from.x, dz = to.z - from.z, lengthSq = dx*dx + dz*dz;
  if (!lengthSq) return false;
  return obstacles.some(({ x, z, clearance }) => {
    const ax = x - from.x, az = z - from.z;
    const along = Math.min(1, (ax*dx + az*dz) / lengthSq);
    return along > 0 && (ax - along*dx)**2 + (az - along*dz)**2 < clearance**2;
  });
}

// Avoid repeating a stalled bearing from the same physical obstruction after
// child replacement or reload. The opposite direction and a lateral escape
// remain available. The hint expires after one world day.
function repeatsStall(stalls, from, to) {
  const dx = to.x - from.x, dz = to.z - from.z, length = Math.hypot(dx, dz);
  if (!length) return false;
  return stalls.some(stall => {
    if (dx * stall.dx + dz * stall.dz < 0.65 * length) return false;
    const x = stall.x + 1.5 * stall.dx, z = stall.z + 1.5 * stall.dz;
    const along = Math.max(0, Math.min(1, ((x - from.x) * dx + (z - from.z) * dz) / (length * length)));
    return Math.hypot(x - from.x - along * dx, z - from.z - along * dz) <= 1;
  });
}

// A fresh survey ray may intersect an old trail without passing exactly
// through either sampled endpoint. Join only at the geometric intersection.
function intersection(a, b, c, d) {
  const dx = b.x - a.x, dz = b.z - a.z, ex = d.x - c.x, ez = d.z - c.z;
  const divisor = cross(dx, dz, ex, ez);
  if (Math.abs(divisor) < 1e-9) {
    // Collinear overlap: either old endpoint on the checked ray is a valid join.
    if (Math.abs(cross(c.x - a.x, c.z - a.z, dx, dz)) > 1e-7) return null;
    return [a, b, c, d].find(p => [ [a,b], [c,d] ].every(([s,e]) =>
      (p.x - s.x) * (p.x - e.x) + (p.z - s.z) * (p.z - e.z) <= 1e-7)) ?? null;
  }
  const t = cross(c.x - a.x, c.z - a.z, ex, ez) / divisor;
  const u = cross(c.x - a.x, c.z - a.z, dx, dz) / divisor;
  return t >= 0 && t <= 1 && u >= 0 && u <= 1 ? { x: a.x + t * dx, z: a.z + t * dz } : null;
}

// Keep the cheapest pending score at the end. A* normally visits a small
// fraction of the bounded survey; ties keep insertion order deterministic.
function enqueue(queue, item) {
  let left = 0, right = queue.length;
  while (left < right) {
    const mid = (left + right) >>> 1;
    if (queue[mid].score > item.score) left = mid + 1;
    else right = mid;
  }
  queue.splice(left, 0, item);
}

// A single observation can rank many frontier and resource lookouts. All
// destinations share the same immutable surveyed geometry for this frame.
const graphs = new WeakMap();
function terrainGraph(memory, observation) {
  const cached = graphs.get(observation);
  if (cached && cached.memory === memory && same(cached.graph.start, observation.player)
    && cached.rays === observation.exploration_points && cached.corridors === observation.map_corridors) return cached.graph;
  const nodes = new Map();
  function vertex(p, lookout = false) {
    const id = key(p);
    let node = nodes.get(id);
    if (!node) {
      node = { ...point(p), links: new Map(), lookout: false };
      nodes.set(id, node);
    }
    if (lookout) node.lookout = true;
    return node;
  }
  function connect(p, q, edge) {
    const a = vertex(p), b = vertex(q);
    if (a === b) return;
    a.links.set(b, edge);
    b.links.set(a, edge);
  }
  function addGrid(survey) {
    if (!survey) return;
    const entry = { x: survey.entry_x, z: survey.entry_z };
    if (valid(entry)) connect(entry, survey);
    for (let x = survey.min_x; x < survey.max_x; x += 4)
      connect({ x, z: survey.z }, { x: x + 4, z: survey.z });
    for (let z = survey.min_z; z < survey.max_z; z += 4)
      connect({ x: survey.x, z }, { x: survey.x, z: z + 4 });
    for (const p of [{ x: survey.min_x, z: survey.z }, { x: survey.max_x, z: survey.z },
      { x: survey.x, z: survey.min_z }, { x: survey.x, z: survey.max_z }]) vertex(p, true);
  }
  const actor = observation.player, start = vertex(actor);
  const walked = new Map(list(memory?.nodes).map(node => [node.id, node]));
  for (const survey of list(memory?.station_surveys)) addGrid(survey);
  for (const node of walked.values()) {
    vertex(node, true).walkedLand = node.passable === true;
    addGrid(node.grid);
  }
  for (const edge of list(memory?.edges)) {
    const a = walked.get(edge.a), b = walked.get(edge.b);
    if (!a || !b) continue;
    connect(a, b, edge.key);
  }
  // observeNavigation saves each turn before updating last_sample. The
  // unfinished straight leg to that exact player sample is also witnessed.
  const last = walked.get(memory?.last);
  if (last && same(actor, memory.last_sample)) connect(actor, last);
  addGrid(readGridSurvey(observation.map_corridors));

  // A stored survey belongs to its exact entry. Fresh rays join old grid and
  // trail segments only where they actually intersect, even inside a single
  // walked-node sampling interval. This preserves small coastal bends.
  const nearby = [], seen = new Set();
  for (const a of nodes.values()) {
    if (distance(actor, a) > 21) continue;
    if (!a.links.size && a !== start) nearby.push({ a, b: a });
    for (const [b, edge] of a.links) if (!seen.has(b)) nearby.push({ a, b, edge });
    seen.add(a);
  }

  // Only the fresh 12u rays can be projected from the current actor. Cached
  // fog endpoints may have been surveyed from a different player position.
  for (const ray of list(observation.exploration_points)) {
    if (!valid(ray) || ray.passable === false || distance(actor, ray) > 12.01 || distance(actor, ray) <= 1) continue;
    connect(actor, ray);
    vertex(ray, true);
    for (const { a, b, edge } of nearby) {
      const meet = intersection(actor, ray, a, b);
      if (!meet) continue;
      connect(actor, meet);
      connect(meet, ray);
      connect(meet, a, edge);
      connect(meet, b, edge);
    }
  }
  const graph = { start, walked, nodes };
  graphs.set(observation, { memory, graph, rays: observation.exploration_points, corridors: observation.map_corridors });
  return graph;
}

export function rememberedRoute(memory, player, anchorId, observation, options = {}) {
  const lookout = list(memory?.nodes).find(n => n.id === anchorId);
  if (!valid(player) || !lookout || distance(player, lookout) <= 2) return null;
  if (lookout.passable === true && distance(player, lookout) <= 64
    && !list(options.failedMoves).some(p => distance(p, lookout) < 5)
    && !options.unsafe?.(lookout, lookout) && !hazardAtLanding(observation ?? {}, memory, lookout)) {
    return { ...point(lookout), native_route: true, kind: 'route', distance: distance(player, lookout), anchor: anchorId };
  }
  if (observation && (list(observation.map_corridors).length || list(observation.exploration_points).length
    || memory.nodes.some(n => n.grid))) {
    const route = terrainRoute(memory, observation, lookout, options, true);
    return route && { ...route, anchor: anchorId };
  }
  return walkedLookoutRoute(memory, player, anchorId, options.unsafe, options.failedMoves);
}

export function stationRoute(memory, observation, station, options = {}) {
  return terrainRoute(memory, observation, station, options, false);
}

export function landmarkSearchNeed(landmark) {
  return `station:${landmark.prefab}:${Math.round(landmark.x)}:${Math.round(landmark.z)}`;
}

function terrainRoute(memory, observation, station, { failedMoves = [], unsafe = () => false, scoutLookout = () => true }, lookoutOnly) {
  const actor = observation?.player;
  if (!valid(actor) || !valid(station)) return null;
  const guards = { resources: list(memory?.resources).filter(target => target.prefab === 'pigguard') };
  const dens = activeSurfaceSpiderDens(observation, memory);
  const obstacles = list(observation.obstacles);
  const unsafeSegment = (from, to) => crossesCollider(obstacles, from, to) || unsafe(from, to) || guardSiteOnApproach(guards, from, to)
    || spiderDenOnApproach(dens, from, to) || mobileHazardOnApproach(memory, from, to) || repeatsStall(list(memory?.stalls), from, to);
  const firstUnsafe = p => list(failedMoves).some(failed => distance(failed, p) <= 1.1)
    || unsafeSegment(actor, p);
  const live = !lookoutOnly && list(observation.structures).find(s => s.prefab === station.prefab && distance(s, station) < 0.5);
  const approach = live?.approach;
  const landing = live?.route_landing;
  if (approach?.reachable === false && ['water','blocked','unrevealed','collider'].includes(approach.reason) && valid(landing)
    && distance(actor, landing) > 1 && distance(actor, landing) <= 64
    && !list(failedMoves).some(p => distance(p, landing) < 5) && !unsafe(landing, landing)
    && !hazardAtLanding(observation, memory, landing, dens)) {
    return { ...point(landing), native_route: true, kind: 'route', distance: distance(actor, landing) };
  }
  if (approach?.reachable && valid(approach) && distance(approach, station) <= 3
    && distance(actor, approach) > 1 && distance(actor, approach) <= 36 && !firstUnsafe(approach)) {
    return { ...point(approach), kind: 'route', distance: distance(actor, approach) };
  }
  const { start, walked, nodes } = terrainGraph(memory, observation);
  const goalNode = lookoutOnly ? nodes.get(key(station)) : null;
  const landmark = !lookoutOnly && list(memory?.structures).find(s => s.prefab === station.prefab && distance(s, station) < 0.5);
  const lookout = walked.get(landmark?.anchor ?? station.anchor);
  const need = lookoutOnly ? null : landmarkSearchNeed(station);
  const held = need && list(memory?.destinations).find(d => d.need === need);
  const visits = need && new Map(list(memory?.searched).filter(s => s.need === need).map(s => [s.sector, s]));
  // A moving obstruction can change the cheapest flank on every observation.
  // Follow a previously selected safe detour waypoint until it is reached.
  const detour = held?.kind === 'station_detour' && distance(actor, held) > 3 ? nodes.get(key(held)) : null;
  const costs = new Map([[start, 0]]), cameFrom = new Map();
  const queue = [{ node: start, cost: 0, score: distance(start, station) }];
  let best = null, bestScore = Infinity, heldGoal = null, reached = null, sighting = null, sightingCost = Infinity;
  const canReacquire = need && !live && distance(start, station) > 35;
  while (queue.length) {
    const { node, cost } = queue.pop();
    if (cost !== costs.get(node)) continue;
    const remaining = distance(node, station);
    // The observer node of a remote station is a valid place to reacquire it.
    // After it becomes visible, the fresh direct-approach check decides access.
    if (detour && node === detour) { heldGoal = node; break; }
    if (goalNode ? node === goalNode : distance(node, start) > 1 && (remaining <= 2
      || (!live && lookout && node === nodes.get(key(lookout)) && distance(actor, station) > 35))) {
      reached ??= node;
      if (!detour) break;
    }
    if (held?.kind === 'station_scout' && same(node, held) && distance(start, node) > 3 && scoutLookout(node)) heldGoal = node;
    if (visits && node.lookout && distance(start, node) >= 5 && scoutLookout(node)) {
      const previous = visits.get(searchSector(node));
      // Prefer a nearby verified vantage inside the station's observation
      // radius. A former visit at the far edge of its 16u sector need not
      // have brought the station into view.
      if (canReacquire && remaining <= 32 && cost <= 24 && cost < sightingCost
        && (!previous || distance(previous, station) > 35)) {
        sighting = node; sightingCost = cost;
      }
      // Scouting can temporarily increase distance to the station. Use the
      // price of reaching each lookout as well as its distance from the goal.
      const score = cost + 2 * remaining;
      if (!previous && score < bestScore) { bestScore = score; best = node; }
    }
    for (const [neighbor, edge] of node.links) {
      if (unsafeSegment(node, neighbor)
        || distance(start, node) <= 1 && distance(start, neighbor) > 1 && firstUnsafe(neighbor)) continue;
      const nextCost = cost + distance(node, neighbor);
      if (nextCost >= (costs.get(neighbor) ?? Infinity)) continue;
      costs.set(neighbor, nextCost);
      cameFrom.set(neighbor, { node, edge });
      enqueue(queue, { node: neighbor, cost: nextCost, score: nextCost + distance(neighbor, station) });
    }
  }
  const followingDetour = detour && heldGoal === detour;
  const destination = followingDetour ? detour : reached ?? sighting ?? heldGoal ?? best;
  if (!destination) return null;
  const path = [];
  for (let p = destination; p !== start; p = cameFrom.get(p).node) path.push(p);
  path.reverse();
  const index = path.findIndex(node => distance(start, node) > 1);
  if (index < 0 || firstUnsafe(path[index])) return null;
  let next = path[index];
  let edge = cameFrom.get(next).edge;
  // A normal walk records samples just over 4u apart. Extend across confirmed
  // land on the same straight, but keep retries on individually attributable edges.
  const denseTrail = !failedMoves.length && distance(start, next) < 4 && path[index + 1]
    && distance(next, path[index + 1]) <= 4;
  let walkedTrail = Boolean(edge);
  for (let i = index + 1; i < path.length; i++) {
    const candidate = path[i];
    walkedTrail ||= Boolean(cameFrom.get(candidate).edge);
    if (distance(start, candidate) > 32
      || Math.abs(distance(start, next) + distance(next, candidate) - distance(start, candidate)) > 0.001
      || walkedTrail && !denseTrail && (failedMoves.length || !next.walkedLand || !candidate.walkedLand || !straightTrail(start, path, i))
      || firstUnsafe(candidate)) break;
    edge = undefined;
    next = candidate;
  }
  const estimate = costs.get(destination) + distance(destination, station);
  let detourPoint = followingDetour ? detour : null;
  if (need && !detourPoint && reached && mobileHazardOnApproach(memory, actor, station)) {
    detourPoint = path.find(p => distance(actor, p) >= 12 && !mobileHazardOnApproach(memory, p, station))
      ?? path.find(p => distance(actor, p) >= 18);
  }
  if (detourPoint) {
    return { ...point(next), kind: 'route', distance: estimate, ...(edge ? { edge } : {}),
      exploration: { need, origin: point(actor), returning: true, destination: { kind: 'station_detour', ...point(detourPoint) } } };
  }
  return { ...point(next), kind: reached ? 'route' : 'scout', distance: estimate, ...(edge ? { edge } : {}),
    ...(!reached ? { exploration: { need, origin: point(actor),
      destination: { kind: 'station_scout', ...point(destination) } } } : {}) };
}
