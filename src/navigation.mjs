import { mushroomPhase, mushroomPickPhase } from './orders.mjs';
import { baseLandmarks } from './base-site.mjs';

// World-bound player memory. Edges come only from consecutive observed player
// positions; a remembered resource is a place to look again, never an action ID.
const list = value => Array.isArray(value) ? value : [];
const valid = point => Number.isFinite(point?.x) && Number.isFinite(point?.z);
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const point = ({ x, z }) => ({ x, z });
export const surveyRegion = p => `${Math.floor(p.x / 48)}:${Math.floor(p.z / 48)}`;
const samePosition = (a, b) => distance(a, b) < 0.001;
const terrain = value => ({
  ...(Number.isInteger(value?.tile) ? { tile: value.tile } : {}),
  ...(typeof value?.road === 'boolean' ? { road: value.road } : {}),
  ...(typeof value?.terrain_type === 'string' ? { terrain_type: value.terrain_type } : {}),
  ...(typeof value?.terrain_class === 'string' ? { terrain_class: value.terrain_class } : {}),
  ...(typeof value?.passable === 'boolean' ? { passable: value.passable } : {}),
});
const resourceActions = new Set(['PICK', 'PICKUP', 'CHOP', 'MINE', 'DIG', 'HAMMER', 'ATTACK', 'OBSERVE']);
export const meatPrey = new Set(['tallbird', 'beefalo', 'catcoon']);
const resourcePriority = site => site.prefab === 'pigguard' ? 2
  : site.products.some(product => product === 'goldnugget' || product === 'meat' || product === 'pigskin') ? 1 : 0;
const guardSiteRadius = 30;
// Native frogs acquire a target within four units. Leave one unit of room
// and resample the frog's position while Wilson is walking.
export const idleFrogClearance = 5;
export const isIdleFrog = mob => mob?.prefab === 'frog' && mob.targeting_player !== true && mob.attacking !== true;
const mobileClearance = { frog: idleFrogClearance, hostile_pig: 14, clockwork: 22, merm: 18 };
const sightLifetime = { frog: 1 / 16, hostile_pig: 1 / 40, clockwork: 1 / 8, merm: 1 / 3 };
const clockworks = new Set(['bishop','knight','rook','bishop_nightmare','knight_nightmare','rook_nightmare']);
export const isSurfaceClockwork = (observation, mob) => observation.world?.shard === 'surface' && clockworks.has(mob.prefab);
const stationPrefabs = new Set(['researchlab', 'researchlab2']);
const landmarkWork = {
  pighouse: ['HAMMER'], pighead: ['HAMMER'],
  livingtree: ['CHOP', 'DIG'], livingtree_halloween: ['CHOP', 'DIG'],
};
const cavePortal = { surface: 'cave_entrance_open', caves: 'cave_exit' };
const caveLandmarks = new Set(['cave_exit', 'lichen', 'daywalker_pillar', 'monkeybarrel', 'dropperweb', 'ancient_altar', 'ancient_altar_broken', 'nightmarelight', 'nightmarefissure']);
const durableStructure = prefab => stationPrefabs.has(prefab) || Object.hasOwn(landmarkWork, prefab) || baseLandmarks.has(prefab) || caveLandmarks.has(prefab);
const sameLandmark = (a, b) => durableStructure(a.prefab) && a.prefab === b.prefab && distance(a, b) < 0.5;
const landmarkPriority = target => stationPrefabs.has(target.prefab) ? 4
  : ['multiplayer_portal', 'multiplayer_portal_moonrock', 'cave_exit'].includes(target.prefab) ? 3
  : caveLandmarks.has(target.prefab) ? 2
  : target.prefab === 'livingtree' || target.prefab === 'livingtree_halloween' ? 2
  : landmarkWork[target.prefab] || baseLandmarks.has(target.prefab) ? 1 : 0;
const stationSurveyRadius = 64;
const stationSurveyLimit = 512;
const gridExtents = ({ x, z, min_x, max_x, min_z, max_z }) => ({ x, z, min_x, max_x, min_z, max_z });
const validExtents = g => g && [g.x,g.z,g.min_x,g.max_x,g.min_z,g.max_z].every(v => finite(v) && v % 4 === 0)
  && g.min_x <= g.x && g.x <= g.max_x && g.min_z <= g.z && g.z <= g.max_z
  && Math.max(g.x-g.min_x, g.max_x-g.x, g.z-g.min_z, g.max_z-g.z) <= 24;

// Preserve the actual checked segments around stations after the rolling
// trail forgets their observer nodes. Only rays sharing a center can merge.
function retainStationSurveys(previous, stations, additions) {
  const nearest = g => Math.min(...stations.map(s => distance(g,s)));
  const grids = new Map(previous.filter(g => nearest(g) <= stationSurveyRadius).map(g => [coverageKey(g),g]));
  for (const grid of additions) {
    if (!validExtents(grid)) throw new Error('Invalid station survey extents.');
    if (nearest(grid) > stationSurveyRadius) continue;
    const k = coverageKey(grid), old = grids.get(k);
    grids.set(k, old ? {x:grid.x,z:grid.z,min_x:Math.min(old.min_x,grid.min_x),max_x:Math.max(old.max_x,grid.max_x),
      min_z:Math.min(old.min_z,grid.min_z),max_z:Math.max(old.max_z,grid.max_z)} : gridExtents(grid));
  }
  const retained = [...grids.values()];
  return retained.length <= stationSurveyLimit ? retained : retained.sort((a,b) => nearest(a)-nearest(b)).slice(0,stationSurveyLimit);
}
const landmarkKey = s => `${s.prefab}:${s.x}:${s.z}`;
const historyLimit = 192;
const landmarkEvent = (s, clock, present) => ({ prefab: s.prefab, ...point(s), clock, present });
const landmarkHint = s => ({ prefab: s.prefab, ...point(s), target_id: `hint:structure:${landmarkKey(s)}`, anchor: null });
const boundedStructures = values => [...values].sort((a,b) => landmarkPriority(a) - landmarkPriority(b)).slice(-32);

function landmarkHistory(memory) {
  if (memory.landmark_history?.length || !Number.isFinite(memory.last_day)) return memory.landmark_history ?? [];
  return memory.structures.filter(s => durableStructure(s.prefab)).map(s => landmarkEvent(s, memory.last_day, true));
}

function rewindLandmarks(history, clock) {
  const past = history.filter(e => e.clock <= clock);
  const active = new Map();
  for (const e of past) {
    if (e.present) active.set(landmarkKey(e), landmarkHint(e));
    else active.delete(landmarkKey(e));
  }
  return { landmark_history: past, structures: boundedStructures(active.values()) };
}

/** Merge earlier sightings as coordinates. The current branch's more recent
 * inspections win and observer-node IDs are never shared across branches. */
export function seedLandmarkHints(memory, sightings, clock, prefabs, observedNodes = [], stationSurveys = []) {
  if (!Array.isArray(prefabs) || !prefabs.length || prefabs.some(p => !durableStructure(p)))
    throw new Error('Choose observed stations or supported resource landmark prefabs.');
  const history = [...landmarkHistory(memory)];
  const structures = new Map(memory.structures.map(s => [landmarkKey(s), s]));
  const original = new Set(structures.keys());
  for (const s of sightings) {
    if (!prefabs.includes(s.prefab)) continue;
    if (!finite(s.x) || !finite(s.z)) throw new Error('Witnessed landmark coordinates must be finite.');
    const key = landmarkKey(s);
    if (!history.some(e => e.clock === clock && landmarkKey(e) === key))
      history.push(landmarkEvent(s, clock, true));
    const newer = history.filter(e => landmarkKey(e) === key && e.clock >= clock).sort((a,b) => b.clock-a.clock)[0];
    if (newer?.present && !structures.has(key)) structures.set(key, landmarkHint(s));
  }
  const retained = boundedStructures(structures.values());
  const stations = retained.filter(s => stationPrefabs.has(s.prefab));
  const selected = sightings.filter(s => prefabs.includes(s.prefab) && stations.some(target => sameLandmark(target,s)));
  const witnessed = [...stationSurveys, ...observedNodes.flatMap(n => n.grid ? [n.grid] : [])];
  const grids = witnessed.filter(g => selected.some(s => distance(s,g) <= stationSurveyRadius));
  return { memory: { ...memory, structures: retained,
    station_surveys: retainStationSurveys(list(memory.station_surveys), stations, grids),
    landmark_history: history.sort((a,b) => a.clock-b.clock).slice(-historyLimit) },
    added: retained.filter(s => !original.has(landmarkKey(s))).length };
}

// The native survey checks each leg at 1u intervals. Keep the four extents
// and the surveyed entry point; isolated terrain samples never create edges.
export function readGridSurvey(corridors) {
  const legs = list(corridors);
  if (!legs.length || legs.length > 5) return null;
  const grid = coordinate => Number.isFinite(coordinate) && coordinate % 4 === 0;
  const entry = legs.find(leg => !grid(leg?.x) || !grid(leg?.z));
  const x = entry?.to_x ?? legs[0]?.x, z = entry?.to_z ?? legs[0]?.z;
  if (!grid(x) || !grid(z)) return null;
  const survey = { x, z, min_x: x, max_x: x, min_z: z, max_z: z,
    entry_x: entry?.x ?? x, entry_z: entry?.z ?? z };
  if (!Number.isFinite(survey.entry_x) || !Number.isFinite(survey.entry_z)
    || Math.abs(survey.entry_x - x) > 2.001 || Math.abs(survey.entry_z - z) > 2.001) return null;
  for (const leg of legs) {
    if (leg === entry) continue;
    if (leg?.x !== x || leg.z !== z || !grid(leg.to_x) || !grid(leg.to_z)
      || (leg.to_x !== x && leg.to_z !== z)
      || Math.abs(leg.to_x - x) + Math.abs(leg.to_z - z) > 24) return null;
    survey.min_x = Math.min(survey.min_x, leg.to_x);
    survey.max_x = Math.max(survey.max_x, leg.to_x);
    survey.min_z = Math.min(survey.min_z, leg.to_z);
    survey.max_z = Math.max(survey.max_z, leg.to_z);
  }
  return survey;
}
const edgeKey = (a, b) => [a, b].sort((x, y) => x - y).join(':');

export function createNavigation() {
  return { nodes: [], edges: [], resources: [], structures: [], cave_links: [], frontiers: [], coverage: [], searched: [], destinations: [], stalls: [], recent_hazards: [], last: null, next_id: 1, blocked: [], last_day: null };
}

// An ordinary resident can carry the hostile tag while idling beside its
// house. The client reports both its current target and transformed form.
export function isIdleResidentPig(mob) {
  return mob?.prefab === 'pigman' && mob.hazard === 'hostile_tag' && mob.targeting_player === false
    && mob.werepig !== true && mob.attacking !== true;
}

export function observeNavigation(memory, observation) {
  if (observation?.lifecycle !== 'in_game' || observation.observation_failed || !valid(observation.player)) return memory;
  let clock = Number.isFinite(observation.world?.day) ? observation.world.day + (Number(observation.world.time) || 0) : null;
  if (clock !== null && clock < memory.last_day && clock >= memory.last_day - 0.001) clock = memory.last_day;
  if (clock !== null && memory.last_day !== null && clock < memory.last_day - 0.001) {
    // The first client frame can follow the native checkpoint by several
    // seconds. With only the restored day known, retain prior-day landmarks
    // whose presence did not change before this frame. Discard future events.
    const history = landmarkHistory(memory);
    const uncertain = new Set(history.filter(e => e.clock > observation.world.day && e.clock <= clock).map(landmarkKey));
    const certain = history.filter(e => !uncertain.has(landmarkKey(e)));
    memory = { ...memory, ...rewindLandmarks(certain, clock), resources: [], searched: [], destinations: [],
      edge_landings: list(memory.edge_landings).filter(leg => Number.isFinite(leg.day) && leg.day <= clock),
      blocked: [], stalls: [], recent_hazards: [], last: null, last_sample: undefined, last_health: undefined };
  }
  const next = { ...memory, nodes: [...memory.nodes], edges: [...memory.edges], last_day: clock ?? memory.last_day };
  // At the edge of sight, disappearance alone cannot reopen a just-obstructed
  // approach. Track only observed mobile hazards in this session. Current
  // identity/form, close fresh inspection and short lifetimes clear stale facts.
  const threats = list(observation.threats);
  const seenIds = new Set([...threats, ...list(observation.mobs)].map(mob => String(mob.target_id)));
  const sightings = [];
  const clockworkMobs = list(observation.mobs).filter(m => isSurfaceClockwork(observation, m) && m.dead !== true);
  for (const mob of clockworkMobs) {
    if (valid(mob) && mob.target_id != null) sightings.push({ ...point(mob), target_id: String(mob.target_id), kind: 'clockwork', seen: clock });
  }
  for (const mob of threats) {
    if (!valid(mob) || mob.target_id == null || isIdleResidentPig(mob)) continue;
    const kind = isSurfaceClockwork(observation, mob) && !clockworkMobs.some(m => m.target_id === mob.target_id) ? 'clockwork'
      : isIdleFrog(mob) ? 'frog'
      : mob.werepig === true || mob.prefab === 'pigman' && (mob.hazard === 'hostile_tag' || mob.targeting_player === true || mob.attacking === true)
        ? 'hostile_pig' : null;
    if (kind) sightings.push({ ...point(mob), target_id: String(mob.target_id), kind, seen: clock });
  }
  const health = observation.player.health?.current;
  const attackingMerm = observation.world?.shard === 'surface' && health < memory.last_health
    && threats.find(mob => mob.prefab === 'merm' && mob.target_id != null && valid(mob)
      && (mob.targeting_player === true || mob.attacking === true) && distance(mob, observation.player) <= 7);
  // Keep the location where Wilson took the hit. A pursuing merm moving away
  // or briefly losing its target does not make that worksite safe to revisit.
  if (attackingMerm) sightings.push({ ...point(observation.player), target_id: String(attackingMerm.target_id), kind: 'merm', seen: clock });
  next.last_health = health;
  next.recent_hazards = clock === null ? [] : [
    ...list(memory.recent_hazards).filter(mob => clock - mob.seen < sightLifetime[mob.kind]
      && (mob.kind === 'merm' ? !attackingMerm || distance(mob, observation.player) > 12
        : !seenIds.has(mob.target_id) && (!Array.isArray(observation.threats) || distance(mob, observation.player) > 12))),
    ...sightings,
  ].slice(-16);
  next.stalls = list(memory.stalls).filter(stall => next.last_day === null || next.last_day - stall.day < 1);
  const grid = tileOrigin(observation.terrain);
  const samples = new Map(memory.coverage.map(sample => [coverageKey(sample, grid), sample]));
  for (const sample of [...list(observation.map_samples), observation.terrain].filter(valid)) {
    const key = coverageKey(sample, grid);
    const previousSample = samples.get(key);
    samples.delete(key);
    samples.set(key, { ...(previousSample && distance(previousSample, sample) < 0.1 ? previousSample : {}), ...point(sample), ...terrain(sample) });
  }
  next.coverage = [...samples.values()].slice(-2048);
  const player = observation.player;
  const region = surveyRegion(player);
  const regions = memory.surveyed ?? [...new Set(memory.nodes.map(surveyRegion))];
  next.surveyed = regions.includes(region) ? regions : [...regions, region].slice(-4096);
  let anchor = next.nodes.find(node => node.id === next.last);
  // Save straight runs sparsely, retaining an intermediate sampled corner
  // whenever the next observation changes bearing. A close point on the
  // opposite bank is never reused as a walked node.
  function addWalked(sample, from) {
    let node = next.nodes.find(candidate => samePosition(candidate, sample));
    if (!node) {
      node = { id: next.next_id++, ...point(sample), ...terrain(sample) };
      next.nodes.push(node);
    }
    if (from && from.id !== node.id && distance(from, sample) <= 8) {
      const key = edgeKey(from.id, node.id);
      if (!next.edges.some(edge => edge.key === key) && !next.blocked.includes(key)) {
        next.edges.push({ key, a: from.id, b: node.id });
      }
    }
    next.last = node.id;
    return node;
  }
  const prior = anchor && memory.last_sample;
  const discontinuity = anchor && distance(prior || anchor, player) > 8;
  if (prior && !samePosition(anchor, prior) && !samePosition(prior, player)) {
    const dx = player.x - anchor.x, dz = player.z - anchor.z, length = dx * dx + dz * dz;
    const t = length && Math.max(0, Math.min(1, ((prior.x - anchor.x) * dx + (prior.z - anchor.z) * dz) / length));
    const turn = Math.hypot(prior.x - anchor.x - t * dx, prior.z - anchor.z - t * dz) > 0.01;
    if (discontinuity || turn || distance(anchor, player) > 8) anchor = addWalked(prior, anchor);
  }
  next.last_sample = { ...terrain(observation.terrain), ...point(player) };
  if (!anchor || discontinuity || distance(anchor, player) >= 4
    || !samePosition(anchor, player) && next.nodes.some(node => samePosition(node, player))) {
    anchor = addWalked(next.last_sample, discontinuity ? null : anchor);
  }
  // Update only the actually sampled location. A nearby anchor can be on the
  // other side of a road or terrain boundary; do not label it by proximity.
  if (valid(observation.terrain) && distance(anchor, observation.terrain) < 0.1) {
    anchor = { ...anchor, ...terrain(observation.terrain) };
    next.nodes = next.nodes.map(node => node.id === anchor.id ? anchor : node);
  }
  const survey = readGridSurvey(observation.map_corridors);
  // Cached surveys keep their original entry. Attach only when that entry
  // was actually reached on this walked leg.
  if (survey && distance(anchor, player) <= 4.001
    && samePosition(player, { x: survey.entry_x, z: survey.entry_z })) {
    anchor = { ...anchor, grid: survey };
    next.nodes = next.nodes.map(node => node.id === anchor.id ? anchor : node);
  }
  const evicted = next.nodes.length > 1024 ? next.nodes[0] : null;
  next.nodes = next.nodes.slice(-1024);
  const ids = new Set(next.nodes.map(node => node.id));
  next.edges = next.edges.filter(edge => ids.has(edge.a) && ids.has(edge.b));
  next.blocked = next.blocked.filter(key => key.split(':').every(id => ids.has(Number(id))));

  const rememberedResources = memory.resources.map(target => target.prefab === 'pigguard'
    ? { ...target, action: 'OBSERVE', guard_site: point(valid(target.guard_site) ? target.guard_site : target) } : target);
  const charcoalSites = rememberedResources.filter(r => r.charcoal_lookout != null && ids.has(r.charcoal_lookout));
  const current = [...list(observation.targets), ...list(observation.threats).filter(target => meatPrey.has(target.prefab) || target.prefab === 'pigguard'),
    ...list(observation.mobs).filter(target => target.prefab === 'pigguard' && target.dead !== true)]
    .filter(target => valid(target) && target.target_id != null
      && (resourceActions.has(target.action) || target.burning === true || meatPrey.has(target.prefab) || target.prefab === 'pigguard'))
    .filter((target, index, all) => all.findIndex(other => String(other.target_id) === String(target.target_id)) === index);
  const currentIds = new Set(current.map(target => String(target.target_id)));
  // Suppress a hint when a fresh look from its observer position does not find
  // it, even if the target was 35 units away. This is not proof of depletion;
  // it prevents endlessly returning to the same unsuccessful lookout.
  next.resources = rememberedResources.filter(target => (ids.has(target.anchor) || target.prefab === 'pigguard')
    && !currentIds.has(target.target_id)
    && !current.some(other => other.prefab === target.prefab && distance(other, target) < 2)
    && (target.prefab === 'pigguard' || (distance(player, target) > 8
      && distance(next.nodes.find(node => node.id === target.anchor), player) > 2)))
    .map(target => !ids.has(target.anchor) && target.anchor !== null ? { ...target, anchor: null } : target);
  for (const target of current) {
    const guard = target.prefab === 'pigguard' && rememberedResources.find(previous => previous.prefab === 'pigguard'
      && (previous.target_id === String(target.target_id) || distance(previous, target) < 2 || distance(previous.guard_site, target) <= guardSiteRadius));
    const usableLookout = target.approach?.reachable === false && rememberedResources.find(previous =>
      previous.approach_reachable === true && ids.has(previous.anchor)
      && (previous.target_id === String(target.target_id) || (previous.prefab === target.prefab && distance(previous, target) < 2)));
    // Returning to the viewing position gives the client a chance to survey
    // fire clearance again. Never ignite from a remembered tree or entity ID.
    let charcoalLookout;
    if (target.burning === true || target.ignitable === true) charcoalLookout = anchor.id;
    else if (target.action === 'CHOP' && !target.burnt && (distance(player, target) > 12 || distance(player, target) < 4 || observation.world?.phase === 'night')) {
      charcoalLookout = charcoalSites.find(r => r.prefab === target.prefab && distance(r, target) < 1)?.charcoal_lookout;
    }
    next.resources.push({ ...point(target), target_id: String(target.target_id), prefab: target.prefab,
      products: [...new Set([target.product, ...list(target.products), ...(meatPrey.has(target.prefab) ? ['meat'] : [])].filter(Boolean))],
      action: target.prefab === 'pigguard' || target.burning === true ? 'OBSERVE' : target.action ?? 'ATTACK', required_tool: target.required_tool, anchor: usableLookout?.anchor ?? anchor.id,
      ...(charcoalLookout != null ? { charcoal_lookout: charcoalLookout } : {}),
      ...(target.prefab === 'pigguard' ? { guard_site: point(guard?.guard_site ?? target) } : {}),
      ...(target.action === 'DIG' && mushroomPickPhase[target.prefab] && mushroomPickPhase[target.prefab] === mushroomPhase(observation.world)
        && Number.isInteger(observation.world.day) ? { closed_on_day: observation.world.day } : {}),
      ...(usableLookout ? { approach_reachable: true } : typeof target.approach?.reachable === 'boolean'
        ? { approach_reachable: target.approach.reachable } : {}) });
  }
  // A forest can fill the cache with trees in a single outing. Evict common
  // sightings first without changing normal search order or pinning dead IDs.
  if (next.resources.length > 512) {
    const expired = new Set([...next.resources].sort((a,b) => resourcePriority(a) - resourcePriority(b))
      .slice(0, next.resources.length - 512));
    next.resources = next.resources.filter(site => !expired.has(site));
  }
  const structures = list(observation.structures).filter(valid);
  const structureIds = new Set(structures.map(target => String(target.target_id)));
  const inspectRadius = target => landmarkWork[target.prefab] && observation.world?.phase === 'night'
    ? (player.in_light ? 2 : 0) : 8;
  next.structures = memory.structures.filter(target => (ids.has(target.anchor) || durableStructure(target.prefab))
    && !structureIds.has(target.target_id) && !structures.some(current => sameLandmark(current, target))
    && (distance(player, target) > inspectRadius(target) || durableStructure(target.prefab) && !Array.isArray(observation.structures))
    && (!['spiderden', 'tallbirdnest'].includes(target.prefab) || distance(next.nodes.find(node => node.id === target.anchor), player) > 2))
    .map(target => !ids.has(target.anchor) && target.anchor !== null ? { ...target, anchor: null } : target);
  for (const target of structures) {
    // A house can enter sight on unrevealed ground. Keep its location even
    // without a workable approach. A previous verified lookout is preferable.
    const work = landmarkWork[target.prefab];
    const source = work && next.resources.find(r => sameLandmark(r, target)
      && work.includes(r.action) && r.approach_reachable === true);
    // A source may remain visible after burning. Retire its location only
    // after inspecting it closely and finding no actionable tree, stump or structure.
    if (work && distance(player, target) <= inspectRadius(target) && Array.isArray(observation.targets)
      && !work.includes(target.action) && !current.some(r => work.includes(r.action) && sameLandmark(r, target))) continue;
    next.structures.push({ ...point(target), target_id: String(target.target_id), prefab: target.prefab, anchor: source?.anchor ?? anchor.id });
  }
  // The same static building can get a new entity ID across sessions. Spend
  // one slot per location so stations and valuable sources survive ordinary churn.
  const unique = new Map(next.structures.map(s => [landmarkKey(s), s]));
  next.structures = boundedStructures(unique.values());
  if (evicted?.grid) next.station_surveys = retainStationSurveys(list(memory.station_surveys),
    next.structures.filter(s => stationPrefabs.has(s.prefab)), [evicted.grid]);
  if (clock !== null) {
    const before = new Map(memory.structures.filter(s => durableStructure(s.prefab)).map(s => [landmarkKey(s), s]));
    const after = new Map(next.structures.filter(s => durableStructure(s.prefab)).map(s => [landmarkKey(s), s]));
    const changes = [];
    for (const [key, s] of before) if (!after.has(key)) changes.push(landmarkEvent(s, clock, false));
    for (const [key, s] of after) if (!before.has(key)) changes.push(landmarkEvent(s, clock, true));
    const history = landmarkHistory(memory);
    next.landmark_history = changes.length ? [...history, ...changes].slice(-historyLimit) : history;
  }
  // Only an observed fog boundary is a frontier. Revealed, unwalked ground
  // belongs to coverage/local routes and cannot invent an endless discovery goal.
  const currentFrontiers = list(observation.fog_frontiers).filter(candidate => valid(candidate)
    && distance(candidate, player) <= 48 && distance(candidate, player) >= 3);
  const surveyed = list(observation.map_samples).some(valid);
  next.frontiers = memory.frontiers.filter(candidate => ids.has(candidate.anchor)
    // Fresh local surveys replace old local intents; unsupported hints are
    // forgotten, without claiming their unsampled positions became revealed.
    && !(surveyed && distance(candidate, player) <= 48)
    && !currentFrontier(candidate, currentFrontiers, player)
    && !next.nodes.some(node => distance(node, candidate) < 6)
    && !(Number.isFinite(candidate.unknown_x) && Number.isFinite(candidate.unknown_z)
      && next.coverage.some(sample => distance(sample, { x: candidate.unknown_x, z: candidate.unknown_z }) < 1))
    && !(distance(next.nodes.find(node => node.id === candidate.anchor), player) <= 2
      && !currentFrontiers.some(current => distance(current, candidate) < 3)));
  for (const candidate of currentFrontiers) {
    if (!next.nodes.some(node => distance(node, candidate) < 3)
      && !next.frontiers.some(existing => existing.anchor === anchor.id && distance(existing, candidate) < 4)) {
      const extras = {};
      for (const name of ['heading_x', 'heading_z', 'unknown_x', 'unknown_z', 'approach_x', 'approach_z']) {
        if (Number.isFinite(candidate[name])) extras[name] = candidate[name];
      }
      next.frontiers.push({ ...point(candidate), ...terrain(candidate), ...extras, anchor: anchor.id });
    }
  }
  next.frontiers = retainDiverseFrontiers(next.frontiers, 512);
  next.destinations = memory.destinations.map(destination => {
    const fresh = destination.kind === 'frontier' && currentFrontier(destination, currentFrontiers, player);
    return fresh ? { ...destination, ...point(fresh), anchor: anchor.id } : destination;
  });
  for (const destination of memory.destinations.filter(entry => entry.kind === 'terrain' && distance(entry, player) <= 3)) {
    const sector = searchSector(destination);
    const prior = next.searched.find(entry => entry.need === destination.need && entry.sector === sector);
    if (!prior) next.searched = [...next.searched,
      { need: destination.need, sector, ...point(destination), visits: 1 }].slice(-512);
    next.destinations = next.destinations.filter(entry => entry !== destination);
  }
  return next;
}

/**
 * Retain up to `limit` frontiers without FIFO-evicting older untested side forks.
 * Keeps at least one representative per distinct spatial sector first, then
 * fills remaining capacity with the most recent frontiers in order.
 */
export function retainDiverseFrontiers(frontiers, limit = 512, sectorSize = 32) {
  if (!Array.isArray(frontiers) || frontiers.length <= limit) return frontiers;
  const sectorOf = f => `${Math.floor(f.x / sectorSize)}:${Math.floor(f.z / sectorSize)}`;
  // Record the most recent index for every distinct spatial sector (preserving early side forks).
  const latestBySector = new Map();
  for (let i = 0; i < frontiers.length; i += 1) {
    latestBySector.set(sectorOf(frontiers[i]), i);
  }
  const keptIndices = new Set();
  const sectorIndices = [...latestBySector.values()].sort((a, b) => a - b);
  if (sectorIndices.length <= limit) {
    for (const idx of sectorIndices) keptIndices.add(idx);
    // Fill remaining slots with the most recent unselected frontiers.
    for (let i = frontiers.length - 1; i >= 0 && keptIndices.size < limit; i -= 1) {
      if (!keptIndices.has(i)) keptIndices.add(i);
    }
  } else {
    // Preserve both oldest trunk forks (first quarter) and newest active branches (three quarters).
    const trunkCount = Math.floor(limit / 4);
    const recentCount = limit - trunkCount;
    for (const idx of sectorIndices.slice(0, trunkCount)) keptIndices.add(idx);
    for (const idx of sectorIndices.slice(-recentCount)) keptIndices.add(idx);
  }
  return frontiers.filter((_, idx) => keptIndices.has(idx));
}

/** Rebase a local discovery intent onto fresh forward fog. Boundaries move as
 * visibility advances; this does not claim the old unknown point was sampled. */
export function currentFrontier(hint, frontiers, player) {
  const exact = frontiers.find(candidate => valid(candidate) && distance(candidate, hint) < 3);
  if (exact) return exact;
  if (!valid(hint) || !valid(player)) return null;
  const length = distance(hint, player);
  if (length < 3 || length > 48) return null;
  const alignment = candidate => ((hint.x - player.x) * (candidate.x - player.x)
    + (hint.z - player.z) * (candidate.z - player.z)) / (length * distance(candidate, player));
  return frontiers.filter(candidate => valid(candidate) && distance(candidate, player) >= 3
    && alignment(candidate) >= Math.cos(Math.PI / 8) - 0.0001)
    .sort((a, b) => alignment(b) - alignment(a))[0] ?? null;
}

export function forgetNavigationTarget(memory, targetId) {
  return { ...memory, resources: memory.resources.filter(target => target.target_id !== String(targetId)) };
}

export function blockNavigationEdge(memory, route) {
  if (!route?.edge) return memory;
  return { ...memory, edges: memory.edges.filter(edge => edge.key !== route.edge),
    blocked: [...new Set([...memory.blocked, route.edge])] };
}

/** A remembered guard area is a witnessed location, never a current attack target. */
export function guardSiteAt(memory, location) {
  if (!valid(location)) return null;
  for (const guard of list(memory?.resources)) {
    if (guard.prefab !== 'pigguard') continue;
    const site = valid(guard.guard_site) ? guard.guard_site : guard;
    if (valid(site) && distance(site, location) <= guardSiteRadius) return site;
  }
  return null;
}

function entersArea(origin, destination, site, radius) {
  const dx = destination.x - origin.x, dz = destination.z - origin.z;
  const lengthSquared = dx * dx + dz * dz;
  if (distance(origin, site) <= radius && dx * (origin.x - site.x) + dz * (origin.z - site.z) >= 0) return false;
  const t = lengthSquared ? Math.max(0, Math.min(1, ((site.x - origin.x) * dx + (site.z - origin.z) * dz) / lengthSquared)) : 0;
  return Math.hypot(site.x - origin.x - t * dx, site.z - origin.z - t * dz) <= radius;
}

export function guardSiteOnApproach(memory, origin, destination) {
  if (!valid(origin) || !valid(destination)) return null;
  for (const target of list(memory?.resources)) {
    if (target.prefab !== 'pigguard') continue;
    const site = valid(target.guard_site) ? target.guard_site : target;
    if (valid(site) && entersArea(origin, destination, site, guardSiteRadius))
      return { ...point(site), prefab: 'pigguard', guard_site: point(site) };
  }
  return null;
}

export function mobileHazardOnApproach(memory, origin, destination) {
  return list(memory?.recent_hazards).some(mob => entersArea(origin, destination, mob, mobileClearance[mob.kind]));
}

export function recentMermHitOnApproach(memory, origin, destination) {
  if (!valid(origin) || !valid(destination)) return null;
  const hit = list(memory?.recent_hazards).find(mob => mob.kind === 'merm' && entersArea(origin, destination, mob, mobileClearance.merm));
  return hit ? { ...hit, prefab: 'merm' } : null;
}

export function surfaceClockworkOnApproach(observation, origin, destination) {
  if (observation.world?.shard !== 'surface') return null;
  return [...list(observation.mobs), ...list(observation.threats)].find(mob => isSurfaceClockwork(observation, mob)
    && mob.dead !== true && valid(mob) && entersArea(origin, destination, mob, mobileClearance.clockwork));
}

export function activeSurfaceSpiderDens(observation, navigation) {
  if (observation.world?.shard !== 'surface' || !['dusk', 'night'].includes(observation.world.phase)) return [];
  return [...list(observation.structures), ...list(navigation?.structures)].filter(s => s.prefab === 'spiderden' && valid(s));
}

export function spiderDenOnApproach(dens, origin, destination) {
  if (!valid(origin) || !valid(destination)) return null;
  return dens.find(den => entersArea(origin, destination, den, 20));
}

export function hazardAtLanding(observation, memory, destination, dens = activeSurfaceSpiderDens(observation, memory)) {
  if (!valid(destination)) return null;
  const guard = guardSiteAt(memory, destination);
  if (guard) return { ...guard, prefab: 'pigguard', guard_site: guard };
  const remembered = list(memory?.recent_hazards).find(mob => distance(mob, destination) <= mobileClearance[mob.kind]);
  return dens.find(den => distance(den, destination) <= 20)
    ?? [...list(observation.mobs), ...list(observation.threats)].find(mob => isSurfaceClockwork(observation, mob)
      && mob.dead !== true && valid(mob) && distance(mob, destination) <= mobileClearance.clockwork)
    ?? (remembered && { ...remembered, prefab: remembered.kind === 'hostile_pig' ? 'pigman' : remembered.kind });
}

/** Return a witnessed segment or nearby graph entrypoint; never a long shortcut. */
export function walkedLookoutRoute(memory, player, anchorId, unsafe = () => false, failedMoves = []) {
  if (!valid(player)) return null;
  const nodes = new Map(memory.nodes.map(node => [node.id, node]));
  const destination = nodes.get(anchorId);
  if (!destination || distance(destination, player) <= 2) return null;
  const neighbors = new Map(memory.nodes.map(node => [node.id, []]));
  const guards = { resources: memory.resources.filter(target => target.prefab === 'pigguard') };
  const obstructed = (from, to) => guardSiteOnApproach(guards, from, to)
    || mobileHazardOnApproach(memory, from, to) || unsafe(from, to);
  for (const edge of memory.edges) {
    // Destination-rooted search follows permitted predecessors. Inside a guard
    // area an outward edge is valid while its inward reverse is not.
    if (!obstructed(nodes.get(edge.a), nodes.get(edge.b))) neighbors.get(edge.b)?.push(edge.a);
    if (!obstructed(nodes.get(edge.b), nodes.get(edge.a))) neighbors.get(edge.a)?.push(edge.b);
  }
  const parents = new Map([[anchorId, null]]), queue = [anchorId];
  for (let index = 0; index < queue.length; index += 1) {
    for (const neighbor of neighbors.get(queue[index])) {
      if (parents.has(neighbor)) continue;
      parents.set(neighbor, queue[index]);
      queue.push(neighbor);
    }
  }
  // move_to already succeeds anywhere within 1u. On a retraced trail there
  // can be many samples inside that circle. Taking the nearest one's parent
  // can repeatedly succeed without moving, or lead back along a later pass.
  // The destination-rooted BFS visits the fewest remaining edges first.
  const nearby = [...nodes.values()].filter(node => distance(node, player) <= 4)
    .sort((a, b) => distance(a, player) - distance(b, player));
  if (!nearby.length) return null;
  const mayEnter = node => !obstructed(player, node) && !failedMoves.some(p => distance(p, node) <= 1.1)
    && !memory.blocked.includes(edgeKey(nearby[0].id, node.id));
  function leg(target) {
    let length = distance(player, target);
    for (let node = target; parents.get(node.id) != null;) {
      const parent = nodes.get(parents.get(node.id));
      length += distance(node, parent);
      node = parent;
    }
    return { ...point(target), anchor: anchorId, distance: length };
  }
  const reached = new Set(nearby.filter(node => parents.has(node.id) && distance(node, player) <= 1 && mayEnter(node)).map(node => node.id));
  for (const id of queue) {
    if (!reached.has(id)) continue;
    const target = nodes.get(parents.get(id));
    if (target && distance(target, player) > 1 && mayEnter(target))
      return { ...leg(target), edge: edgeKey(id, target.id) };
  }
  if (reached.size) return null;
  // After a reload the closest sample can belong to an isolated component.
  // Re-enter the nearest destination-connected lookout before using its edges.
  const entry = nearby.find(node => parents.has(node.id) && mayEnter(node));
  return entry ? leg(entry) : null;
}

// An odd number of tiles moves the boundary by half a tile. Use the
// client's center for the current footing, including at negative positions.
export function tileOrigin(terrain) {
  const center = terrain?.tile_center;
  const offset = n => n - Math.floor(n / 4) * 4 - 2;
  return valid(center) ? { x: offset(center.x), z: offset(center.z) } : { x: 0, z: 0 };
}
const coverageKey = (value, { x = 0, z = 0 } = {}) =>
  `${Math.floor((value.x - x) / 4)}:${Math.floor((value.z - z) / 4)}`;
export const searchSector = value => `${Math.floor(value.x / 16)}:${Math.floor(value.z / 16)}`;
export function worldNavigationKey(world) {
  return typeof world?.id === 'string' && world.id.length > 0 && ['surface', 'caves'].includes(world.shard)
    ? JSON.stringify([world.id, world.shard]) : null;
}

// Both endpoints must come from the current client view. Entity IDs are local to
// a shard session, so the durable link contains only witnessed places.
export function observedCaveEndpoint(observation, targetId) {
  const { player, world } = observation;
  const world_key = worldNavigationKey(world);
  if (!world_key || !valid(player)) return null;
  const sites = list(observation.structures).filter(site => valid(site) && site.prefab === cavePortal[world.shard]);
  const site = targetId !== undefined ? sites.find(site => site.target_id === targetId && site.travel_available === true)
    : sites.filter(site => site.map_visible === true && distance(site, player) <= 12)
      .sort((a, b) => distance(a, player) - distance(b, player))[0];
  return site ? { world_key, shard: world.shard, prefab: site.prefab, ...point(site) } : null;
}

export function rememberCaveLink(memory, link) {
  const matches = old => ['surface', 'caves'].some(shard => old[shard].world_key === link[shard].world_key
    && samePosition(old[shard], link[shard]));
  return { ...memory, cave_links: [...list(memory.cave_links).filter(old => !matches(old)), link].slice(-32) };
}

export function rememberWormhole(memory, from, to) {
  const elsewhere = link => link.every(p => distance(p, from) > 0.5 && distance(p, to) > 0.5);
  return { ...memory, destinations: [], wormholes: [...list(memory.wormholes).filter(elsewhere), [point(from), point(to)]].slice(-32) };
}

/** Planner intent is shared between tasks, but never itself authorizes a move. */
export function commitNavigationPlan(memory, plan) {
  const search = plan?.exploration;
  if (!search?.destination) return memory;
  return { ...memory, destinations: [...memory.destinations.filter(entry => entry.need !== search.need),
    { need: search.need, ...search.destination }].slice(-12) };
}

/** A completed exploratory leg witnesses a search; dispatch and interruptions do not. */
export function recordEdgeLanding(memory, action) {
  const { from, landing, end_reason } = action.result ?? {};
  if (!valid(from) || !valid(landing) || !valid(action.args) ||
    !['arrived','stalled','boundary_ended','interrupted'].includes(end_reason)) return memory;
  const fact = { from: point(from), requested: point(action.args), landing: { ...point(landing), passable: landing.passable,
    terrain_type: landing.terrain_type, overhang: landing.overhang, web: landing.web }, end_reason, day: memory.last_day };
  const prior = list(memory.edge_landings).filter(record =>
    distance(record.from, from) > 0.5 || distance(record.requested, action.args) > 0.5 || record.end_reason !== end_reason);
  const next = { ...memory, edge_landings: [...prior,fact].slice(-64) };
  if (end_reason === 'stalled') {
    const remaining = distance(landing, action.args);
    if (remaining > 0.1 && Number.isFinite(memory.last_day)) {
      const stall = { ...point(landing), dx: (action.args.x - landing.x) / remaining,
        dz: (action.args.z - landing.z) / remaining, day: memory.last_day };
      next.stalls = [...list(memory.stalls), stall].slice(-32);
    }
  }
  return next;
}

export function recordNavigationResult(memory, action, observation, plan, collectedNeed) {
  // A native no-displacement receipt identifies one unsuccessful approach.
  // Record the actual stopping point and bearing, even when an action spans
  // several grid edges. Cancellations, busy animations and combat are not stalls.
  if (action.verb === 'move_to' && action.status === 'failed' && ['route', 'scout'].includes(plan?.navigation?.kind)
    && typeof action.error === 'string' && action.error.includes('Movement stalled')
    && valid(observation?.player) && valid(action.args) && Number.isFinite(memory.last_day)) {
    const origin = observation.player, remaining = distance(origin, action.args);
    if (remaining > 1) {
      const stall = { ...point(origin), dx: (action.args.x - origin.x) / remaining,
        dz: (action.args.z - origin.z) / remaining, day: memory.last_day };
      const others = list(memory.stalls).filter(old => distance(old, origin) > 1 || old.dx * stall.dx + old.dz * stall.dz < 0.9);
      memory = { ...memory, stalls: [...others, stall].slice(-32) };
    }
  }
  const receipt = action.result;
  if (['harvest', 'work'].includes(action.verb) && action.status === 'succeeded' && typeof collectedNeed === 'string'
    && typeof receipt?.product === 'string' && Number.isFinite(receipt.gained) && receipt.gained > 0
    && Number.isFinite(receipt.count) && receipt.count >= receipt.gained
    && observation.inventory?.counts?.[receipt.product] >= receipt.count) {
    memory = { ...memory, destinations: memory.destinations.filter(entry => entry.need !== collectedNeed) };
  }
  const search = plan?.exploration;
  if (!search || action.verb !== 'move_to' || action.status === 'cancelled') return memory;
  const held = memory.destinations.find(entry => entry.need === search.need);
  const reached = valid(observation?.player) && held && distance(observation.player, held) <= 3;
  const failed = action.status === 'failed';
  const next = { ...memory, destinations: memory.destinations.filter(entry => entry.need !== search.need || (!reached && !failed)) };
  if (search.destination?.kind === 'station_scout') {
    if (!reached || action.status !== 'succeeded') return next;
    const sector = searchSector(held);
    const prior = memory.searched.find(entry => entry.need === search.need && entry.sector === sector);
    next.searched = [...memory.searched.filter(entry => entry !== prior), {
      need: search.need, sector, ...point(held), visits: Math.min(8, (prior?.visits ?? 0) + 1),
    }].slice(-512);
    return next;
  }
  if (search.returning || action.status !== 'succeeded' || !valid(search.origin)
    || !valid(observation?.player) || distance(search.origin, observation.player) < 3) return next;
  const sector = searchSector(search.origin);
  const old = memory.searched.find(entry => entry.need === search.need && entry.sector === sector);
  next.searched = [...memory.searched.filter(entry => entry !== old),
    { need: search.need, sector, ...point(search.origin), visits: Math.min(8, (old?.visits ?? 0) + 1) }].slice(-512);
  return next;
}

const hintId = value => `hint:${value.action ?? 'structure'}:${value.prefab}:${value.x}:${value.z}`;
const limits = { nodes: 1024, edges: 4096, resources: 512, structures: 32, frontiers: 512,
  coverage: 2048, searched: 512, destinations: 12, blocked: 4096 };
const finite = value => Number.isFinite(value) && Math.abs(value) <= 1e7;
const textValue = value => typeof value === 'string' && value.length > 0 && value.length <= 200;
const cleanGrid = ({ x, z, min_x, max_x, min_z, max_z, entry_x, entry_z }) =>
  ({ x, z, min_x, max_x, min_z, max_z, entry_x, entry_z });
const cleanSpatial = value => ({ ...point(value), ...terrain(value) });

/** Persist facts, never a native entity ID or an in-flight route. */
export function snapshotNavigation(memory) {
  const snapshot = {
    nodes: memory.nodes.map(value => ({ ...cleanSpatial(value), id: value.id, ...(value.grid ? { grid: cleanGrid(value.grid) } : {}) })),
    edges: memory.edges.map(value => ({ key: value.key, a: value.a, b: value.b })),
    resources: memory.resources.map(value => ({ ...cleanSpatial(value), target_id: hintId(value.prefab === 'pigguard' ? { ...value, action: 'OBSERVE' } : value), prefab: value.prefab,
      products: [...value.products], action: value.prefab === 'pigguard' ? 'OBSERVE' : value.action, anchor: value.anchor,
      ...(value.required_tool ? { required_tool: value.required_tool } : {}),
      ...(value.charcoal_lookout != null && memory.nodes.some(node => node.id === value.charcoal_lookout) ? { charcoal_lookout: value.charcoal_lookout } : {}),
      ...(value.closed_on_day != null ? { closed_on_day: value.closed_on_day } : {}),
      ...(typeof value.approach_reachable === 'boolean' ? { approach_reachable: value.approach_reachable } : {}),
      ...(value.prefab === 'pigguard' ? { guard_site: point(valid(value.guard_site) ? value.guard_site : value) } : {}) })),
    structures: memory.structures.map(value => ({ ...cleanSpatial(value), target_id: hintId(value), prefab: value.prefab, anchor: value.anchor })),
    cave_links: list(memory.cave_links).map(link => Object.fromEntries(['surface', 'caves'].map(shard => {
      const e = link[shard];
      return [shard, { shard, world_key: e.world_key, prefab: e.prefab, ...point(e) }];
    }))),
    wormholes: list(memory.wormholes).map(link => link.map(point)),
    surveyed: memory.surveyed ?? [...new Set(memory.nodes.map(surveyRegion))],
    station_surveys: list(memory.station_surveys).map(gridExtents),
    landmark_history: landmarkHistory(memory).map(e => landmarkEvent(e, e.clock, e.present)),
    frontiers: memory.frontiers.map(value => ({ ...cleanSpatial(value), anchor: value.anchor,
      ...Object.fromEntries(['heading_x', 'heading_z', 'unknown_x', 'unknown_z', 'approach_x', 'approach_z']
        .filter(name => Number.isFinite(value[name])).map(name => [name, value[name]])) })),
    coverage: memory.coverage.map(cleanSpatial),
    edge_landings: list(memory.edge_landings),
    stalls: list(memory.stalls).map(({ x, z, dx, dz, day }) => ({ x, z, dx, dz, day })),
    searched: memory.searched.map(value => ({ need: value.need, sector: value.sector, ...point(value), visits: value.visits })),
    destinations: [], last: null, next_id: memory.next_id, blocked: [], last_day: memory.last_day,
  };
  validateNavigation(snapshot);
  return snapshot;
}

function validateNavigation(value) {
  const fail = detail => { throw new Error(`Invalid navigation snapshot: ${detail}.`); };
  if (!value || typeof value !== 'object' || Array.isArray(value)) fail('expected an object');
  if (value.surveyed !== undefined && (!Array.isArray(value.surveyed) || value.surveyed.length > 4096
    || !value.surveyed.every(id => typeof id === 'string' && /^-?\d{1,6}:-?\d{1,6}$/.test(id)))) fail('invalid surveyed regions');
  if (value.wormholes !== undefined && (!Array.isArray(value.wormholes) || value.wormholes.length > 32
    || !value.wormholes.every(link => Array.isArray(link) && link.length === 2 && link.every(valid) && distance(...link) > 1)))
    fail('invalid witnessed wormhole pair');
  if (value.cave_links !== undefined) {
    if (!Array.isArray(value.cave_links) || value.cave_links.length > 32) fail('invalid cave links');
    for (const link of value.cave_links) for (const shard of ['surface', 'caves']) {
      const e = link?.[shard];
      if (!e || e.shard !== shard || e.prefab !== cavePortal[shard] || !finite(e.x) || !finite(e.z)
        || typeof e.world_key !== 'string' || e.world_key.length > 512) fail('invalid cave endpoint');
      let key;
      try { key = JSON.parse(e.world_key); } catch { fail('invalid cave endpoint world key'); }
      if (e.world_key !== worldNavigationKey({ id: key?.[0], shard })) fail('cave endpoint is on the wrong shard');
    }
  }
  for (const [name, limit] of Object.entries(limits)) {
    if (!Array.isArray(value[name]) || value[name].length > limit) fail(`${name} must be an array of at most ${limit} entries`);
  }
  if (value.edge_landings !== undefined && (!Array.isArray(value.edge_landings) || value.edge_landings.length > 64 ||
    !value.edge_landings.every(e => valid(e.from) && valid(e.requested) && valid(e.landing)
      && ['arrived','interrupted','boundary_ended','stalled'].includes(e.end_reason)))) fail('invalid cave edge landing');
  if (value.stalls !== undefined) {
    if (!Array.isArray(value.stalls) || value.stalls.length > 32) fail('at most 32 traversal stalls are supported');
    for (const stall of value.stalls) {
      if (![stall?.x, stall?.z, stall?.dx, stall?.dz, stall?.day].every(finite)
        || Math.abs(Math.hypot(stall.dx, stall.dz) - 1) > 0.001 || stall.day < 0) fail('invalid traversal stall');
    }
  }
  if (value.station_surveys !== undefined && (!Array.isArray(value.station_surveys)
    || value.station_surveys.length > stationSurveyLimit || !value.station_surveys.every(validExtents)))
    fail('invalid station survey geometry');
  if (value.landmark_history !== undefined) {
    if (!Array.isArray(value.landmark_history) || value.landmark_history.length > historyLimit) fail('invalid landmark history length');
    let prior = 0;
    for (const e of value.landmark_history) {
      if (!durableStructure(e?.prefab) || !finite(e.x) || !finite(e.z) || !finite(e.clock)
        || e.clock < prior || e.clock > value.last_day || typeof e.present !== 'boolean') fail('invalid historical landmark sighting');
      prior = e.clock;
    }
  }
  if (!Number.isSafeInteger(value.next_id) || value.next_id < 1) fail('next_id must be a positive integer');
  if (value.last !== null || value.destinations.length || value.blocked.length) fail('persisted transient routing state is forbidden');
  if (value.last_day !== null && (!finite(value.last_day) || value.last_day < 0)) fail('last_day must be a valid world clock');
  const spatial = entry => {
    if (!entry || !finite(entry.x) || !finite(entry.z)) fail('spatial coordinates must be finite');
    if (entry.tile !== undefined && !Number.isInteger(entry.tile)) fail('tile must be an integer');
    for (const name of ['road', 'passable']) if (entry[name] !== undefined && typeof entry[name] !== 'boolean') fail(`${name} must be boolean`);
    for (const name of ['terrain_type', 'terrain_class']) if (entry[name] !== undefined && !textValue(entry[name])) fail(`${name} must be text`);
  };
  const ids = new Set();
  for (const entry of value.nodes) {
    spatial(entry);
    if (!Number.isSafeInteger(entry.id) || entry.id < 1 || entry.id >= value.next_id || ids.has(entry.id)) fail('node IDs must be unique positive integers below next_id');
    if (entry.grid !== undefined) {
      const g = entry.grid;
      if (!validExtents(g)
        || ![g.entry_x,g.entry_z].every(finite) || Math.abs(g.entry_x - g.x) > 2.001 || Math.abs(g.entry_z - g.z) > 2.001
        || distance(entry, { x: g.entry_x, z: g.entry_z }) > 4.001) fail('invalid surveyed grid corridors');
    }
    ids.add(entry.id);
  }
  for (const entry of value.edges) {
    if (!ids.has(entry.a) || !ids.has(entry.b) || entry.a === entry.b || entry.key !== edgeKey(entry.a, entry.b)) fail('edge must reference witnessed nodes');
  }
  for (const name of ['resources', 'structures', 'frontiers']) for (const entry of value[name]) {
    spatial(entry);
    const durable = name === 'structures' && durableStructure(entry.prefab)
      || name === 'resources' && entry.prefab === 'pigguard' && entry.action === 'OBSERVE' && valid(entry.guard_site);
    if (!ids.has(entry.anchor) && !(durable && entry.anchor === null)) fail(`${name} must reference an observer node`);
    if (name !== 'frontiers' && (!textValue(entry.prefab) || !textValue(entry.target_id) || entry.target_id !== hintId(entry))) fail(`${name} requires a synthetic spatial hint ID`);
    if (name === 'resources' && (!resourceActions.has(entry.action) || !Array.isArray(entry.products)
      || entry.products.length > 16 || !entry.products.every(textValue)
      || (entry.closed_on_day !== undefined && (!mushroomPickPhase[entry.prefab] || entry.action !== 'DIG'
        || !Number.isSafeInteger(entry.closed_on_day) || entry.closed_on_day < 0))
      || (entry.charcoal_lookout !== undefined && (!ids.has(entry.charcoal_lookout) || !['OBSERVE', 'CHOP'].includes(entry.action)))
      || (entry.required_tool !== undefined && !textValue(entry.required_tool))
      || (entry.approach_reachable !== undefined && typeof entry.approach_reachable !== 'boolean'))) fail('resource action or products are invalid');
    if (name === 'resources' && entry.guard_site !== undefined) {
      if (entry.prefab !== 'pigguard' || entry.action !== 'OBSERVE') fail('guard_site requires a non-action pigguard sighting');
      spatial(entry.guard_site);
    }
    if (name === 'frontiers') for (const field of ['heading_x', 'heading_z', 'unknown_x', 'unknown_z', 'approach_x', 'approach_z']) {
      if (entry[field] !== undefined && !finite(entry[field])) fail('frontier coordinates must be finite');
    }
  }
  value.coverage.forEach(spatial);
  for (const entry of value.searched) {
    spatial(entry);
    if (!textValue(entry.need) || entry.sector !== searchSector(entry) || !Number.isInteger(entry.visits) || entry.visits < 1 || entry.visits > 8) fail('searched sectors are invalid');
  }
}

export function restoreNavigation(snapshot) {
  validateNavigation(snapshot);
  // Reconstruct only the public schema; unknown fields cannot become authority.
  return snapshotNavigation(snapshot);
}
