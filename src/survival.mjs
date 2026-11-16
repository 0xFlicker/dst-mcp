import { rememberedRoute } from './navigation.mjs';

// Goal planning runs beside the MCP server. Every action still goes through the
// client mod and the game's native validation; this module only uses observations.
const aliases = { science_machine: 'researchlab', alchemy_engine: 'researchlab2', log_suit: 'armorwood' };
const safeFoods = new Set(['carrot', 'carrot_cooked', 'berries', 'berries_cooked',
  'berries_juicy', 'berries_juicy_cooked', 'seeds', 'seeds_cooked', 'butterflywings', 'butter']);
const recoveryFoods = ['butter', 'butterflywings', 'carrot_cooked', 'carrot'];
const workActions = new Set(['CHOP', 'MINE', 'DIG', 'HAMMER']);
const pickupActions = new Set(['PICK', 'PICKUP']);
const toolForAction = { CHOP: 'axe', MINE: 'pickaxe', DIG: 'shovel', HAMMER: 'hammer' };
const prototypers = { researchlab: 1, researchlab2: 2 };
export const manageableMobs = new Set(['spider', 'spider_warrior', 'hound', 'firehound', 'icehound', 'frog', 'pigman']);
const maxVisited = 512;
const foodReserveHunger = 75;
const opportunisticRadius = 8;
const starterReserves = { cutgrass: 12, twigs: 12, flint: 4, log: 12, rocks: 12 };

const list = value => Array.isArray(value) ? value : [];
const recipeName = name => aliases[name] ?? name;
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const validPoint = point => Number.isFinite(point?.x) && Number.isFinite(point?.z);
const count = (observation, prefab) => Math.max(0, Number(observation.inventory?.counts?.[prefab]) || 0);
const items = observation => list(observation.inventory?.items);
const equipped = observation => Object.values(observation.inventory?.equipped ?? {}).filter(Boolean);
const torchRemaining = item => Number.isFinite(item?.percent) ? item.percent : 1;
const hasTorch = observation => items(observation).some(item => item.prefab === 'torch' && torchRemaining(item) > 0.2);
const heldTorch = observation => equipped(observation).find(item => item.prefab === 'torch' && torchRemaining(item) > 0);
const isNight = observation => observation.world?.phase === 'night';
const hungry = (observation, threshold) => Number.isFinite(observation.player?.hunger?.current)
  ? observation.player.hunger.current <= threshold
  : Number.isFinite(observation.player?.hunger?.percent) && observation.player.hunger.percent <= threshold / 150;
const edibleItems = observation => items(observation).filter(item => safeFoods.has(item.prefab)
  && item.can_eat !== false && item.item_id && item.location !== 'equipped');
const foodItem = observation => edibleItems(observation).sort((a, b) =>
  (a.perish_percent ?? 1) - (b.perish_percent ?? 1)
  || (b.hunger_value ?? 0) - (a.hunger_value ?? 0))[0];
export const carriedFoodHunger = observation => edibleItems(observation).reduce((total, item) =>
  total + Math.max(0, Number(item.hunger_value) || 0) * Math.max(1, Number(item.count) || 1), 0);

function canCarry(observation, prefab) {
  if (observation.inventory?.full !== true || observation.inventory?.free_slots > 0) return true;
  return items(observation).some(item => item.prefab === prefab && item.count < item.max_stack);
}

/** Light extent is supplied by the native rendered light, with its own margin.
 * A remembered source or a lit player alone says nothing about the worksite. */
export function stationaryLightAt(observation, point = observation.player) {
  if (!validPoint(point)) return null;
  return list(observation.lights).find(light => validPoint(light) && light.radius > 0
    && distance(point, light) <= light.radius && distance(point, light) >= (light.min_radius ?? 0)) ?? null;
}

function workspaceLit(observation, target = observation.player) {
  const origin = observation.player;
  if (!validPoint(origin) || !validPoint(target)) return false;
  const dx = target.x - origin.x, dz = target.z - origin.z;
  const lengthSquared = dx * dx + dz * dz;
  return list(observation.lights).some(light => {
    if (!validPoint(light) || !(light.radius > 0) || distance(origin, light) > light.radius
      || distance(target, light) > light.radius) return false;
    const along = lengthSquared === 0 ? 0 : Math.max(0, Math.min(1,
      ((light.x - origin.x) * dx + (light.z - origin.z) * dz) / lengthSquared));
    return Math.hypot(light.x - origin.x - along * dx, light.z - origin.z - along * dz) >= (light.min_radius ?? 0);
  });
}
const recoveryFood = observation => recoveryFoods.map(prefab => items(observation).find(item => item.prefab === prefab
  && item.can_eat === true && item.item_id && item.location !== 'equipped')).find(Boolean);
const issue = (verb, args, reason, extra = {}) => ({ status: 'running', command: { verb, args }, reason, ...extra });
const blocked = (reason, extra = {}) => ({ status: 'blocked', reason, ...extra });
const waiting = reason => ({ status: 'waiting', reason });

// This is a clearance check of the proposed straight approach, not a global
// navigation proof: the native pathfinder may take a different route. Recheck
// live threats and damage while actions run.
function threatOnApproach(observation, destination, ignoredTarget) {
  const origin = observation.player;
  if (!validPoint(origin) || !validPoint(destination)) return null;
  const dx = destination.x - origin.x, dz = destination.z - origin.z;
  const lengthSquared = dx * dx + dz * dz;
  const fightingGroup = ignoredTarget != null && list(observation.threats).some(threat =>
    manageableMobs.has(threat.prefab) && String(threat.target_id) === String(ignoredTarget));
  return list(observation.threats).find(threat => {
    if (ignoredTarget != null && String(threat.target_id) === String(ignoredTarget)) return false;
    // Native combat handles the observed common-mob group and incoming attacks.
    // Do not recursively retarget because each opponent blocks another one.
    if (fightingGroup && manageableMobs.has(threat.prefab)) return false;
    if (!validPoint(threat)) return false;
    const originClearance = distance(origin, threat);
    // A creature entering the screening margin must not trap every direction:
    // this dot product makes distance nondecreasing along the entire segment.
    // Require a clear endpoint; the independent <=8-unit danger stop remains.
    if (originClearance >= 8 && originClearance <= 10 && distance(destination, threat) >= 12
      && dx * (origin.x - threat.x) + dz * (origin.z - threat.z) >= 0) return false;
    const along = lengthSquared === 0 ? 0 : Math.max(0, Math.min(1,
      ((threat.x - origin.x) * dx + (threat.z - origin.z) * dz) / lengthSquared));
    return Math.hypot(threat.x - origin.x - along * dx, threat.z - origin.z - along * dz) <= 10;
  }) ?? null;
}

function threatReason(threat) {
  return `The direct approach passes within 10 units of observed ${threat.prefab ?? 'hostile creature'} at (${threat.x.toFixed(1)}, ${threat.z.toFixed(1)}); choose another route or clear the threat.`;
}

export function immediateThreat(observation) {
  return list(observation.threats).find(target => manageableMobs.has(target.prefab) && target.attackable === true
    && target.target_id != null && validPoint(target) && validPoint(observation.player)
    && (target.targeting_player === true || distance(target, observation.player) <= 6));
}

function combatRecoveryTarget(observation, memory) {
  const id = memory.combat_recovery?.target_id;
  return id == null ? null : [...list(observation.threats), ...list(observation.targets)].find(target =>
    String(target.target_id) === id && target.attackable === true && validPoint(target)) ?? null;
}

function pressing(observation, target) {
  return target && validPoint(observation.player) && (target.targeting_player === true || distance(target, observation.player) <= 6);
}

function danger(observation, { retreat = false, hunt = false, combatTarget } = {}) {
  const health = observation.player?.health;
  if (observation.lifecycle === 'ghost' || (Number.isFinite(health?.current) && health.current <= 0)) return 'The player must be alive.';
  if (retreat) return null;
  const threat = list(observation.threats).find(entity => !manageableMobs.has(entity.prefab)
    && (combatTarget == null || String(entity.target_id) !== String(combatTarget))
    && !(hunt && ['tallbird', 'beefalo'].includes(entity.prefab))
    && Number.isFinite(entity.distance) && entity.distance <= 8);
  return threat ? `Nearby ${threat.prefab ?? 'hostile creature'} is within 8 units; take control before continuing.` : null;
}

export function safeRetreatRoute(observation, destination, requireClearEndpoint, route) {
  const origin = observation.player;
  if (!validPoint(origin) || !validPoint(destination)) return false;
  const dx = destination.x - origin.x, dz = destination.z - origin.z;
  const lengthSquared = dx * dx + dz * dz;
  const gap = route?.kind === 'gap';
  return list(observation.threats).every(threat => {
    if (!validPoint(threat)) return false;
    const endpointClearance = distance(destination, threat);
    if (requireClearEndpoint && endpointClearance < (gap ? 10 : 12)) return false;
    const clearance = distance(origin, threat);
    const dot = dx * (origin.x - threat.x) + dz * (origin.z - threat.z);
    const along = lengthSquared === 0 ? 0 : Math.max(0, Math.min(1,
      ((threat.x - origin.x) * dx + (threat.z - origin.z) * dz) / lengthSquared));
    const segmentClearance = Math.hypot(threat.x - origin.x - along * dx, threat.z - origin.z - along * dz);
    if (gap) {
      // Only the already witnessed surrounding group gets this exception. A
      // newly arriving threat still screens the whole remaining corridor.
      if (clearance >= 20 || !list(route.close_threats).includes(String(threat.target_id))) return segmentClearance > 10;
      // A pursuer behind us must not cancel an escape merely by following.
      if (dot >= 0) return true;
      return endpointClearance > clearance
        && segmentClearance >= Math.min(1, clearance);
    }
    if (clearance < 20) return dot >= 0;
    return segmentClearance > 10;
  });
}

export function observedThreatWithin(observation, radius) {
  return validPoint(observation.player) && list(observation.threats).some(threat =>
    validPoint(threat) && distance(threat, observation.player) < radius);
}

export function retreatExits(observation, memory = {}) {
  const origin = observation.player;
  if (!validPoint(origin)) return [];
  const candidates = list(observation.exploration_points).filter(destination => validPoint(destination)
    && distance(origin, destination) >= 5 && distance(origin, destination) <= 35
    && !list(memory.failed_moves).some(failed => distance(destination, failed) < 5));
  const outward = candidates.filter(destination => safeRetreatRoute(observation, destination, true));
  if (outward.length) return outward;
  const threats = list(observation.threats);
  const surrounding = threats.filter(threat => validPoint(threat) && distance(origin, threat) <= 8);
  if (!surrounding.length || surrounding.some(threat => threat.target_id == null)) return [];
  // The mod exposes 12-unit local ground samples. When surrounded, none can
  // be 12 units from every nearby creature. A 10-unit endpoint plus at least
  // five units of improvement escapes the cluster without inventing ground.
  const route = { kind: 'gap', close_threats: surrounding.map(threat => String(threat.target_id)).slice(0, 32) };
  const initialClearance = Math.min(...threats.map(threat => distance(origin, threat)));
  return candidates.filter(destination => safeRetreatRoute(observation, destination, true, route)
    && Math.min(...threats.map(threat => distance(destination, threat))) >= initialClearance + 5)
    .map(destination => ({ ...destination, retreat_route: route }));
}

/** Called during a child action so a long mining or walking command cannot hide
 * an urgent change. The runner stops that action and replans from a fresh frame. */
export function survivalInterrupt(observation, { retreat = false, hunt = false, combatTarget, destination, retreatRoute, workspace, emergencyEscape = false } = {}) {
  const dangerReason = danger(observation, { retreat, hunt, combatTarget });
  if (dangerReason) return { reason: dangerReason, terminal: true, kind: 'danger' };
  const torch = heldTorch(observation);
  if (torch && ['day', 'dusk'].includes(observation.world?.phase)) {
    return { reason: 'Stow the torch during day and dusk to preserve its fuel.', kind: 'stow_light' };
  }
  const stationary = !retreat && workspace && workspaceLit(observation, workspace);
  if (isNight(observation) && ((!torch || torchRemaining(torch) < (emergencyEscape ? 0 : 0.12)) && !stationary
    || workspace && !stationary)) {
    return { reason: 'Pause work to prepare or replace night lighting.', kind: 'light' };
  }
  // Pursuers may follow behind a valid escape. Replan only when new positions
  // make the remaining segment approach a threat or cross another threat's
  // corridor. Endpoint separation is required for new legs, not every frame
  // of a leg already being followed by a moving pursuer.
  if (retreat && destination && !safeRetreatRoute(observation, destination, false, retreatRoute)) {
    return { reason: 'Threat positions changed; stop and choose a new outward retreat route.', kind: 'route' };
  }
  // Finish the bounded defensive action before eating; cancelling it would
  // immediately choose the same still-targeting opponent again.
  if (!retreat && !combatTarget && hungry(observation, 15) && foodItem(observation)) {
    return { reason: 'Pause work to eat before hunger becomes critical.', kind: 'food' };
  }
  if (!retreat && !combatTarget && immediateThreat(observation)) {
    return { reason: 'A common hostile creature is targeting or immediately blocking the player; clear it and resume the goal.', kind: 'combat' };
  }
  if (!retreat && !combatTarget && validPoint(destination) && threatOnApproach(observation, destination)) {
    return { reason: 'An observed creature obstructs the current approach; replan a detour or clear the blocking creature.', kind: 'route' };
  }
  return null;
}

function structuresIn(observation) {
  return list(observation.structures).filter(entity => validPoint(entity))
    .map(({ target_id, prefab, x, z }) => ({ target_id, prefab, x, z }));
}

function createTravelMemory(observation, goal) {
  const waypoints = list(goal.waypoints).map(point => ({ x: point?.x, z: point?.z }));
  let cursor = 0;
  // Starting on a waypoint is witnessed arrival, not a command inference.
  while (cursor < waypoints.length && validPoint(observation.player)
    && validPoint(waypoints[cursor]) && distance(observation.player, waypoints[cursor]) <= 1) cursor += 1;
  return { waypoints, cursor };
}

export function createSurvivalMemory(observation, goal, navigation) {
  return {
    start_day: observation.world?.day, navigation,
    visited: validPoint(observation.player) ? [{ x: observation.player.x, z: observation.player.z }] : [],
    failed_targets: [], failed_moves: [], failures: {},
    structures: structuresIn(observation), exploration_steps: 0,
    ...(goal?.type === 'travel' ? { travel: createTravelMemory(observation, goal) } : {}),
  };
}

function failureKey(action) {
  return `${action.verb}:${action.args?.recipe ?? action.args?.item_id ?? action.args?.target_id
    ?? (validPoint(action.args) ? `${action.args.x},${action.args.z}` : '')}`;
}

export function isTransientBusyFailure(action) {
  // This native pre-dispatch rejection says nothing about the target or ground.
  // Other failures, including timeout after dispatch, remain failure evidence.
  return action.status === 'failed' && typeof action.error === 'string'
    && action.error.endsWith('Player is busy; wait for the current animation');
}

/** Store only witnessed outcomes, never infer inventory or structures from a
 * submitted command. The caller replaces its memory with this returned value. */
export function recordSurvivalResult(memory, action, observation) {
  const transientBusy = isTransientBusyFailure(action);
  const next = {
    ...memory,
    visited: [...list(memory.visited)], failed_targets: [...list(memory.failed_targets)],
    failed_moves: [...list(memory.failed_moves)], failures: { ...memory.failures },
    structures: [...list(memory.structures)], exploration_steps: memory.exploration_steps ?? 0,
    placed_torches: list(memory.placed_torches).filter(torch =>
      !items(observation).some(item => String(item.item_id) === torch.target_id)),
    ...(memory.travel ? { travel: { ...memory.travel, waypoints: memory.travel.waypoints.map(point => ({ ...point })) } } : {}),
  };
  if (action.status === 'succeeded' && action.verb === 'toss_torch'
    && action.result?.lit === true && action.result.target_id != null && validPoint(action.result)) {
    const torch = { target_id: String(action.result.target_id), x: action.result.x, z: action.result.z };
    next.placed_torches = [...next.placed_torches.filter(existing => existing.target_id !== torch.target_id), torch].slice(-4);
  }
  if (action.verb === 'attack' && action.opportunistic_hunt && !transientBusy) next.butterfly_hunts = (memory.butterfly_hunts ?? 0) + 1;
  if (action.status === 'succeeded' && action.verb === 'craft' && action.result?.built === true
    && prototypers[action.result.product] && action.result.target_id != null && Number.isFinite(action.finished_at)) {
    next.prototyper_startup = { target_id: String(action.result.target_id), finished_at: action.finished_at };
  }
  if (action.status === 'succeeded' && action.verb === 'craft' && action.result?.built === true
    && action.result.product === 'campfire' && action.result.target_id != null && isNight(observation) && !hasTorch(observation)) {
    next.emergency_campfire = { target_id: String(action.result.target_id), day: observation.world?.day,
      finished_at: action.finished_at };
  }
  if (next.travel && action.verb === 'move_to') {
    const route = next.travel;
    const index = Math.min(route.cursor, route.waypoints.length - 1);
    const waypoint = route.waypoints[index];
    if (validPoint(waypoint) && validPoint(action.args) && distance(waypoint, action.args) < 0.000001) {
      if (action.status === 'failed' && !transientBusy) route.error = `Waypoint ${index + 1} failed; inspect the route before starting another travel task.`;
      if (action.status === 'succeeded') {
        if (!validPoint(observation.player) || distance(observation.player, waypoint) > 1) {
          route.error = `Waypoint ${index + 1} has no observed arrival despite a completed move; inspect the player position.`;
        } else {
          route.cursor = Math.max(route.cursor, index + 1);
          // Consecutive duplicate/near-identical waypoints can share one actual
          // arrival. Unrelated moves, food collection, and visited points cannot.
          while (route.cursor < route.waypoints.length
            && distance(observation.player, route.waypoints[route.cursor]) <= 1) route.cursor += 1;
        }
      }
    }
  }
  for (const structure of structuresIn(observation)) {
    if (!next.structures.some(existing => existing.target_id === structure.target_id
      || (existing.prefab === structure.prefab && distance(existing, structure) < 1))) {
      next.structures.push(structure);
    }
  }
  next.structures = next.structures.slice(-32);
  if (action.status === 'failed' && !transientBusy) {
    if (action.verb === 'move_to' && validPoint(action.args)) next.failed_moves.push({ x: action.args.x, z: action.args.z });
    next.failures[failureKey(action)] = (next.failures[failureKey(action)] ?? 0) + 1;
    const opponent = action.verb === 'attack' && [...list(observation.threats), ...list(observation.targets)].find(target =>
      String(target.target_id) === String(action.args?.target_id) && target.attackable === true && validPoint(target)
      && (manageableMobs.has(target.prefab) || ['tallbird', 'beefalo'].includes(target.prefab)) && pressing(observation, target));
    if (opponent) next.combat_recovery = { target_id: String(opponent.target_id), error: action.error ?? 'Native attack failed.' };
    if (action.args?.target_id && (!opponent || next.failures[failureKey(action)] >= 2)) next.failed_targets.push(String(action.args.target_id));
  } else if (action.status === 'succeeded') {
    delete next.failures[failureKey(action)];
    if (action.verb === 'attack' && String(action.args?.target_id) === next.combat_recovery?.target_id) delete next.combat_recovery;
    if (action.verb === 'move_to' && validPoint(observation.player)) {
      const actual = { x: observation.player.x, z: observation.player.z };
      if (!next.visited.some(point => distance(point, actual) < 5)) {
        next.visited.push(actual);
        next.exploration_steps += 1;
      }
    }
  }
  next.visited = next.visited.slice(-maxVisited);
  next.failed_targets = [...new Set(next.failed_targets)].slice(-100);
  next.failed_moves = next.failed_moves.slice(-40);
  return next;
}

function knownStructures(observation, memory) {
  // Locations remembered from previous observations are ordinary player memory,
  // not server topology. Current observations always take precedence.
  return [...structuresIn(observation), ...list(memory.navigation?.structures ?? memory.structures)];
}

/** Pure one-step planner. Re-run only after the current native action completes.
 * Counts in gather/craft goals are desired inventory totals, not dispatch counts. */
export function planSurvival(observation, goal, memory = {}) {
  const plan = recoverPlacedTorch(observation, goal, memory, planSurvivalStep(observation, goal, memory));
  if (goal?.type !== 'travel') return plan;
  const route = memory.travel ?? createTravelMemory(observation ?? {}, goal);
  let cursor = route.cursor;
  const last = route.waypoints.at(-1);
  if (cursor === route.waypoints.length && validPoint(last) && validPoint(observation?.player)
    && distance(last, observation.player) > 1) cursor -= 1;
  return { ...plan, waypoint_index: cursor < route.waypoints.length ? cursor + 1 : null,
    remaining: route.waypoints.length - cursor, waypoint_count: route.waypoints.length };
}

function recoverPlacedTorch(observation, goal, memory, plan) {
  if (!observation?.player || observation.player.busy || plan.status === 'blocked' || goal?.type === 'retreat'
    || plan.combat_target != null || plan.safety === 'stow_light' || (plan.safety === 'food' && hungry(observation, 35))) return plan;
  const daylight = ['day', 'dusk'].includes(observation.world?.phase);
  const destination = plan.command?.verb === 'move_to' ? plan.command.args
    : plan.command?.verb === 'harvest' ? list(observation.targets).find(target =>
      String(target.target_id) === String(plan.command.args.target_id)) : null;
  if (!daylight && plan.status !== 'succeeded' && !validPoint(destination)) return plan;
  const owned = new Set(list(memory.placed_torches).map(torch => torch.target_id));
  const target = list(observation.targets).filter(target => target.prefab === 'torch' && target.action === 'PICKUP'
    && owned.has(String(target.target_id)) && validPoint(target) && validPoint(observation.player)
    && distance(target, observation.player) <= opportunisticRadius
    && !items(observation).some(item => String(item.item_id) === String(target.target_id)))
    .sort((a, b) => distance(a, observation.player) - distance(b, observation.player))
    .find(target => {
      if (daylight || plan.status === 'succeeded') return true;
      const light = list(observation.lights).find(light => String(light.target_id) === String(target.target_id));
      return !light || !validPoint(light) || !(light.radius > 0)
        || distance(destination, light) > Math.min(light.radius, opportunisticRadius);
    });
  if (!target) return plan;
  const targetId = String(target.target_id);
  const extra = { recovering_torch: targetId };
  if (list(memory.failed_targets).includes(targetId)) {
    return blocked('The placed torch could not be recovered; inspect its pickup and inventory space before continuing.', extra);
  }
  const threat = threatOnApproach(observation, target);
  if (threat) return blocked(`Cannot safely recover the placed torch. ${threatReason(threat)}`, extra);
  if (!canCarry(observation, 'torch')) return blocked('Inventory is full; make room to recover the nearby placed torch.', extra);
  if (isNight(observation)) {
    const held = heldTorch(observation);
    if (!held || torchRemaining(held) <= 0.2) {
      const spare = items(observation).find(item => item.prefab === 'torch' && item.item_id && torchRemaining(item) > 0.2);
      if (!spare) return blocked('Keep the placed light until a usable spare torch is available for safe pickup.', extra);
      return issue('equip', { item_id: String(spare.item_id) },
        'Equip the spare torch before recovering the placed light, so pickup cannot leave darkness.', { ...extra, safety: 'light' });
    }
  }
  return issue('harvest', { target_id: targetId },
    'Recover the nearby torch placed by this task before leaving the finished workspace.', extra);
}

function planSurvivalStep(observation, goal, memory = {}) {
  if (!observation || observation.observation_failed) return blocked('A valid client observation is required.');
  if (observation.lifecycle !== 'in_game' || !observation.player) return blocked('The player must be alive and in the game.');
  if (observation.player.controls_enabled === false) return blocked('Player controls are unavailable; close blocking menus.');
  if (observation.inventory?.active_item) return blocked('Put away the active cursor item before autonomous play.');
  const passiveFood = goal?.type === 'recover' ? recoveryFood(observation) : null;
  const recoveredOpponent = combatRecoveryTarget(observation, memory);
  const dangerReason = danger(observation, { retreat: goal?.type === 'retreat', hunt: goal?.type === 'hunt',
    combatTarget: pressing(observation, recoveredOpponent) ? recoveredOpponent.target_id : undefined });
  if (dangerReason) return blocked(dangerReason);
  if (observation.player.busy) return waiting('Waiting for the native action animation to finish.');
  if (!goal || !['gather', 'craft', 'science_and_backpack', 'survive', 'travel', 'scout', 'retreat', 'recover', 'hunt'].includes(goal.type)) return blocked('Unknown survival goal.');

  const recipes = observation.recipes ?? {};
  const failedTargets = new Set(list(memory.failed_targets).map(String));
  const observedTargets = list(observation.targets).filter(target => !failedTargets.has(String(target.target_id)))
    .sort((a, b) => (a.distance ?? Infinity) - (b.distance ?? Infinity));
  const targets = observedTargets.filter(target => !threatOnApproach(observation, target));
  const structures = knownStructures(observation, memory);
  const holdingTorch = heldTorch(observation);
  const atNight = isNight(observation);
  const opponent = pressing(observation, recoveredOpponent) ? recoveredOpponent : immediateThreat(observation)
    ?? (goal.type === 'hunt' ? list(observation.threats).find(target => ['tallbird', 'beefalo'].includes(target.prefab)
      && target.targeting_player === true && target.attackable === true && validPoint(target)) : null);
  const ingredients = name => list(recipes[recipeName(name)]?.ingredients)
    .filter(ingredient => typeof ingredient.prefab === 'string' && Number.isFinite(ingredient.amount) && ingredient.amount > 0);
  // Prepare the first torch AND a replacement before dusk. A single unheld
  // torch is the first light, not evidence that replacement light is reserved.
  const usableTorches = items(observation).filter(item => item.prefab === 'torch' && torchRemaining(item) > 0.2)
    .reduce((total, item) => total + (item.count ?? 1), 0);
  const reserveTorchCopies = Math.max(0, 2 - usableTorches);
  const preparingMachineAndPack = goal.type === 'science_and_backpack'
    && !structures.some(structure => structure.prefab === 'researchlab') && count(observation, 'backpack') === 0;
  const reserveCampfire = ['gather', 'craft', 'science_and_backpack', 'survive'].includes(goal.type)
    && !list(observation.player.skills).includes('wilson_torch_7') && !workspaceLit(observation);
  const reserveTotals = new Map();
  for (const ingredient of [
    ...ingredients('torch').map(ingredient => ({ ...ingredient, amount: ingredient.amount * reserveTorchCopies })),
    ...(preparingMachineAndPack ? ingredients('backpack') : []),
    ...(reserveCampfire ? ingredients('campfire') : []),
  ]) reserveTotals.set(ingredient.prefab, (reserveTotals.get(ingredient.prefab) ?? 0) + ingredient.amount);
  const reserve = [...reserveTotals].map(([prefab, amount]) => ({ prefab, amount }));
  const reserveAmount = prefab => reserve.reduce((total, ingredient) => total + (ingredient.prefab === prefab ? ingredient.amount : 0), 0);
  const availableItem = prefab => items(observation).filter(item => item.prefab === prefab && item.item_id && item.percent !== 0)
    .sort((a, b) => (b.percent ?? 1) - (a.percent ?? 1))[0];
  const isEquipped = prefab => equipped(observation).some(item => item.prefab === prefab);
  const failureCount = (verb, args) => memory.failures?.[failureKey({ verb, args })] ?? 0;

  function command(verb, args, reason, extra = {}) {
    if (failureCount(verb, args) >= 2) return blocked(`Repeated ${verb} failure; inspect the game before retrying.`, extra);
    // Vanilla equips a newly crafted hand item into empty hands. Keep an
    // actually owned tool equipped before a nonurgent torch craft so the torch
    // lands directly in inventory instead of spending fuel during a stow step.
    if (verb === 'craft' && args.recipe === 'torch' && !atNight
      && !observation.inventory?.equipped?.hands) {
      const tool = ['pickaxe', 'axe', 'shovel', 'spear'].map(availableItem)
        .find(item => item && item.percent !== 0);
      if (tool) return command('equip', { item_id: String(tool.item_id) },
        `Equip the owned ${tool.prefab} before crafting a torch into inventory.`, extra);
    }
    const destination = verb === 'move_to' ? args : ['harvest', 'work', 'attack'].includes(verb)
      ? [...observedTargets, ...list(observation.threats)].find(target => String(target.target_id) === args.target_id) : null;
    const threat = threatOnApproach(observation, destination ?? args, extra.combat_target);
    if (threat) return obstructionPlan(destination ?? args, extra);
    if (isNight(observation) && destination && (!holdingTorch || torchRemaining(holdingTorch) <= 0.2)
      && (verb === 'move_to' || !workspaceLit(observation, destination))) {
      const torch = items(observation).find(item => item.prefab === 'torch' && torchRemaining(item) > 0.2 && item.item_id);
      if (torch) return issue('equip', { item_id: String(torch.item_id) }, 'Carry light before leaving the stationary workspace.',
        { safety: 'light', ...(verb === 'move_to' ? { before_move: { x: args.x, z: args.z } } : {}) });
      return blocked('A usable carried torch is required before leaving the stationary workspace.');
    }
    return issue(verb, args, reason, { ...extra,
      ...(verb === 'harvest' && atNight && !holdingTorch && workspaceLit(observation, destination)
        ? { workspace: { x: destination.x, z: destination.z } } : {}),
    });
  }

  function engage(target, reason, shelteredDefense = false) {
    if (target?.attackable !== true || target.target_id == null || !validPoint(target)) {
      return blocked('The blocking creature has no current native attack target; choose another observed route.');
    }
    const targetId = String(target.target_id);
    if (failedTargets.has(targetId) && !(pressing(observation, target) && failureCount('attack', { target_id: targetId }) === 1)) {
      return blocked(`The attack on ${target.prefab} failed; inspect the native result before another attempt.`);
    }
    const weapon = ['hambat', 'spear', 'axe', 'pickaxe', 'hammer'].map(availableItem).find(Boolean);
    if (!weapon) {
      if (recipes.axe?.can_build && ingredients('axe').every(item => count(observation, item.prefab) >= item.amount)) {
        return build('axe', count(observation, 'axe') + 1, [], true);
      }
      return blocked(`A usable weapon is needed to clear ${target.prefab}; gather tool ingredients along another route.`);
    }
    const light = shelteredDefense && workspaceLit(observation, target) ? null : prepareWorkspace(target, targetId);
    if (light) return { ...light, combat_target: targetId };
    const extra = { combat_target: targetId, ...(atNight ? { workspace: { x: target.x, z: target.z } } : {}) };
    const helmet = availableItem('footballhat');
    if (helmet && !isEquipped('footballhat')) return command('equip', { item_id: String(helmet.item_id) }, 'Equip the football helmet before combat.', extra);
    if (String(observation.inventory?.equipped?.hands?.item_id) !== String(weapon.item_id)) {
      return command('equip', { item_id: String(weapon.item_id) }, `Equip ${weapon.prefab} for ${target.prefab}.`, extra);
    }
    return command('attack', { target_id: targetId }, reason, extra);
  }

  function combatEscape(target) {
    const extra = { emergency_escape: true, combat_target: String(target.target_id), safety: 'retreat' };
    const route = retreatExits(observation, memory).sort((a, b) => distance(b, target) - distance(a, target))[0];
    if (!route) return blocked('The current encounter has no observed outward escape route remaining.', extra);
    if (atNight && !holdingTorch) {
      const torch = items(observation).filter(item => item.prefab === 'torch' && item.item_id && torchRemaining(item) > 0)
        .sort((a, b) => torchRemaining(b) - torchRemaining(a))[0];
      if (!torch) return blocked('Combat requires an escape, but no positive-fuel carried light is available for the night route.', extra);
      return command('equip', { item_id: String(torch.item_id) }, 'Use remaining torch fuel for the observed emergency escape.', extra);
    }
    return issue('move_to', { x: route.x, z: route.z },
      `Escape the still-observed ${target.prefab} along an outward route; resume the objective after clearance.`,
      { ...extra, ...(route.retreat_route ? { retreat_route: route.retreat_route } : {}) });
  }

  function obstructionPlan(destination, extra = {}) {
    const threat = threatOnApproach(observation, destination, extra.combat_target);
    if (!threat) return blocked('The blocked approach changed; observe a fresh route before continuing.', extra);
    const detours = list(observation.exploration_points).filter(point => validPoint(point)
      && distance(point, observation.player) >= 5 && distance(point, observation.player) <= 35
      && distance(point, destination) < distance(observation.player, destination) + 4
      && !list(memory.visited).some(previous => distance(previous, point) < 5)
      && !list(memory.failed_moves).some(previous => distance(previous, point) < 5)
      && !threatOnApproach(observation, point));
    detours.sort((a, b) => distance(a, destination) - distance(b, destination));
    if (detours.length) return command('move_to', { x: detours[0].x, z: detours[0].z },
      `Go around observed ${threat.prefab} to continue the resource goal.`, { ...extra, detour: true });
    if (manageableMobs.has(threat.prefab) && threat.attackable === true) {
      return engage(threat, `Clear the observed ${threat.prefab} blocking the required resource route, then resume the goal.`);
    }
    return blocked(threatReason(threat), extra);
  }

  function huntMeat() {
    const creatures = [...observedTargets, ...list(observation.threats)].filter((target, index, all) =>
      target.target_id != null && target.attackable === true && validPoint(target)
      && ['tallbird', 'beefalo'].includes(target.prefab)
      && all.findIndex(other => String(other.target_id) === String(target.target_id)) === index);
    const isolated = creatures.filter(target => !creatures.some(other => other !== target && distance(other, target) < 15)
      && !list(observation.threats).some(other => String(other.target_id) !== String(target.target_id)
        && validPoint(other) && distance(other, target) < 12)
      && !failedTargets.has(String(target.target_id))
      && !threatOnApproach(observation, target, target.target_id));
    isolated.sort((a, b) => distance(a, observation.player) - distance(b, observation.player));
    if (isolated.length) return engage(isolated[0], `Hunt the isolated observed ${isolated[0].prefab} for meat; verify the natural drops afterward.`);
    return explore(creatures.length ? 'Observed meat animals are grouped or obstructed; look for an isolated animal.'
      : 'Look for an observed isolated tallbird or beefalo for meat.', [{ prefab: 'meat', amount: 1 }]);
  }

  function prepareWorkspace(target = observation.player, combatTarget) {
    if (!atNight) return null;
    if (!validPoint(target)) return waiting('A current worksite position is required before working near night.');
    if (workspaceLit(observation, target) && hasTorch(observation)) return null;
    const canToss = list(observation.player.skills).includes('wilson_torch_7');
    const tree = targets.find(candidate => candidate.ignitable === true && validPoint(candidate)
      && (!target.target_id || candidate.target_id !== target.target_id)
      && distance(candidate, target) >= 4 && distance(candidate, target) <= 6
      && distance(candidate, observation.player) >= 4 && distance(candidate, observation.player) <= 6);
    const campfire = recipes.campfire;
    const canBuildFire = campfire?.can_build && validPoint(campfire.placement)
      && distance(campfire.placement, observation.player) <= 3
      && ingredients('campfire').every(ingredient => count(observation, ingredient.prefab) >= ingredient.amount);
    if (!hasTorch(observation)) {
      const plan = build('torch', count(observation, 'torch') + 1, [], true);
      return plan && { ...plan, safety: 'light', reason: `Prepare emergency light for the worksite. ${plan.reason}` };
    }
    if (!holdingTorch || torchRemaining(holdingTorch) <= 0.2) {
      const torch = items(observation).find(item => item.prefab === 'torch' && torchRemaining(item) > 0.2 && item.item_id);
      return { ...command('equip', { item_id: String(torch.item_id) }, 'Carry light while preparing the night worksite.'), safety: 'light' };
    }
    if (distance(observation.player, target) > 2) {
      const length = distance(observation.player, target);
      const destination = { x: target.x + (observation.player.x - target.x) / length,
        z: target.z + (observation.player.z - target.z) / length };
      return { ...command('move_to', destination, 'Bring the torch to the observed worksite before establishing stationary light.', { combat_target: combatTarget }), safety: 'light' };
    }
    if (canToss) {
      if (usableTorches < 2) {
        const plan = build('torch', count(observation, 'torch') + 1, [], true);
        return plan && { ...plan, safety: 'light', reason: `Keep a spare before tossing the working torch. ${plan.reason}` };
      }
      return { ...command('toss_torch', { x: observation.player.x, z: observation.player.z },
        'Place Wilson\'s lit torch at the worksite, keeping a spare for escape.', { combat_target: combatTarget }), safety: 'light' };
    }
    if (tree) return { ...command('ignite', { target_id: String(tree.target_id) },
      'Light the currently observed isolated tree, then verify the workspace light.'), safety: 'light' };
    if (canBuildFire) {
      return { ...command('craft', { recipe: 'campfire', x: campfire.placement.x, z: campfire.placement.z },
        'Build a nearby campfire for productive night work while retaining the emergency torch.', { combat_target: combatTarget }), safety: 'light' };
    }
    return waiting('Keep the torch equipped; no verified stationary light or affordable safe worksite is available.');
  }

  function pickupBackpack(desired = 1) {
    if (count(observation, 'backpack') >= desired) return null;
    const backpack = list(observation.targets).find(target => target.action === 'PICKUP'
      && target.prefab === 'backpack' && target.target_id && validPoint(target));
    if (!backpack) return null;
    if (failedTargets.has(String(backpack.target_id))) {
      return blocked('The observed backpack could not be picked up; inspect inventory space before crafting another.');
    }
    const threat = threatOnApproach(observation, backpack);
    if (threat) return obstructionPlan(backpack);
    return command('harvest', { target_id: String(backpack.target_id) },
      'Pick up the currently observed backpack before spending materials on another.');
  }

  function returnTo(anchor, reason, deficits = [], returnTarget) {
    const route = memory.navigation && rememberedRoute(memory.navigation, observation.player, anchor);
    if (!route || list(memory.failed_moves).some(point => distance(point, route) < 1)) return null;
    // Searching for torch materials may itself require a daylight return.
    if (!hasTorch(observation) && ingredients('torch').length
      && ingredients('torch').every(item => count(observation, item.prefab) >= item.amount)) {
      return { ...command('craft', { recipe: 'torch' }, 'Prepare a torch before returning along a remembered route.'), safety: 'light' };
    }
    return command('move_to', { x: route.x, z: route.z }, reason,
      { deficits, navigation: route, ...(returnTarget ? { return_target: { ...returnTarget, anchor } } : {}) });
  }

  function prioritizeReturn(candidates, kind) {
    const held = memory.return_target?.kind === kind ? memory.return_target : null;
    const matches = candidate => held && (kind === 'frontier'
      ? distance(candidate, held) < 3 : String(candidate.target_id) === held.target_id);
    return candidates.sort((a, b) => Number(Boolean(matches(b))) - Number(Boolean(matches(a)))
      || distance(a, observation.player) - distance(b, observation.player));
  }

  function returnToResource(matches, label, deficits, chain = [], safety = false) {
    const remembered = prioritizeReturn(list(memory.navigation?.resources).filter(target => matches(target)
      && !failedTargets.has(target.target_id) && !observedTargets.some(current => String(current.target_id) === target.target_id)), 'resource');
    let unsafeRoute = null;
    for (const target of remembered) {
      if (!rememberedRoute(memory.navigation, observation.player, target.anchor)) continue;
      if (workActions.has(target.action)) {
        const tool = target.required_tool ?? toolForAction[target.action];
        if (chain.includes(`recipe:${tool}`) || isNight(observation)) continue;
        if (!availableItem(tool)) return build(tool, 1, [...chain, `resource:${label}`], safety);
      }
      const route = returnTo(target.anchor, `Return along observed ground to look for last-seen ${label}.`, deficits,
        { kind: 'resource', target_id: target.target_id });
      if (route?.status === 'blocked') unsafeRoute ??= route;
      else if (route) return route;
    }
    return unsafeRoute;
  }

  function explore(reason, deficits) {
    const visited = [...list(memory.visited), ...list(memory.navigation?.nodes)];
    const frontiers = prioritizeReturn(list(memory.navigation?.frontiers).filter(point =>
      !list(memory.failed_moves).some(failed => distance(point, failed) < 5)
      && !list(memory.inspected_frontiers).some(inspected => distance(point, inspected) < 3)), 'frontier');
    const frontierPlan = frontier => returnTo(memory.return_target?.kind === 'frontier'
      && distance(frontier, memory.return_target) < 3 ? memory.return_target.anchor : frontier.anchor,
      `${reason} Return along observed ground to an unexplored direction.`, deficits,
      { kind: 'frontier', x: frontier.x, z: frontier.z });
    if (memory.return_target?.kind === 'frontier') {
      const held = frontiers.find(frontier => distance(frontier, memory.return_target) < 3);
      const route = held && frontierPlan(held);
      if (route && route.status !== 'blocked') return route;
    }
    const localRoutes = list(observation.exploration_points).filter(point => validPoint(point)
      && validPoint(observation.player) && distance(point, observation.player) <= 35
      && distance(point, observation.player) >= 5
      && !list(memory.failed_moves).some(failed => distance(point, failed) < 5)
      && !visited.some(previous => distance(point, previous) < 6));
    const candidates = localRoutes.filter(point => !threatOnApproach(observation, point));
    candidates.sort((a, b) => {
      const novelty = point => visited.length ? Math.min(...visited.map(previous => distance(point, previous))) : distance(point, observation.player);
      return novelty(b) - novelty(a);
    });
    if (!candidates.length) {
      for (const frontier of frontiers) {
        const route = frontierPlan(frontier);
        if (route && route.status !== 'blocked') return route;
      }
      const threat = localRoutes.length && threatOnApproach(observation, localRoutes[0]);
      if (threat) return obstructionPlan(localRoutes[0], { deficits });
      return blocked(`${reason} ${threat ? threatReason(threat) : 'No new locally visible, passable route is available.'}`, { deficits });
    }
    return command('move_to', { x: candidates[0].x, z: candidates[0].z }, `${reason} Explore a visible route.`, { deficits });
  }

  function obtain(prefab, desired, chain = [], safety = false) {
    const missing = Math.max(0, desired - count(observation, prefab));
    if (!missing) return null;
    const deficits = [{ prefab, amount: missing }];
    if (!canCarry(observation, prefab)) {
      return blocked(`Inventory is full; make room for ${prefab}.`, { deficits });
    }
    const source = targets.find(target => pickupActions.has(target.action)
      && (target.product === prefab || list(target.products).includes(prefab)));
    if (source) {
      if (atNight && !holdingTorch && !workspaceLit(observation, source)) {
        const torch = items(observation).find(item => item.prefab === 'torch' && torchRemaining(item) > 0.2 && item.item_id);
        if (torch) return { ...command('equip', { item_id: String(torch.item_id) }, 'Carry the emergency torch before leaving the lit workspace.'), safety: 'light' };
        return blocked(`It is dark; cannot safely gather ${prefab} outside stationary light.`, { deficits });
      }
      return command('harvest', { target_id: String(source.target_id) }, `Collect ${prefab} (${missing} still needed).`,
        { deficits, ...(atNight && !holdingTorch ? { workspace: { x: source.x, z: source.z } } : {}) });
    }
    const recipe = Object.entries(recipes).find(([name, value]) => !value.structure && (value.product ?? name) === prefab)?.[0];
    if (recipe && !chain.includes(`recipe:${recipe}`)) return build(recipe, desired, chain, safety);
    const work = targets.find(target => workActions.has(target.action)
      && (target.product === prefab || list(target.products).includes(prefab)));
    if (work) return workResource(work, prefab, desired, chain, safety);
    const unsafeSource = observedTargets.find(target => (pickupActions.has(target.action) || workActions.has(target.action))
      && (target.product === prefab || list(target.products).includes(prefab)) && threatOnApproach(observation, target));
    if (unsafeSource) return obstructionPlan(unsafeSource, { deficits });
    if (prefab === 'meat') return huntMeat();
    const route = returnToResource(target => target.products.includes(prefab), prefab, deficits, chain, safety);
    if (route) return route;
    return explore(`No collectable ${prefab} is currently observed.`, deficits);
  }

  function workResource(work, prefab, desired, chain = [], safety = false) {
    const deficits = [{ prefab, amount: Math.max(0, desired - count(observation, prefab)) }];
    const tool = work.required_tool ?? toolForAction[work.action];
    const item = availableItem(tool);
    if (!item) {
      if (chain.includes(`recipe:${tool}`)) return explore(`Loose ${prefab} is needed before crafting ${tool}.`, deficits);
      return build(tool, count(observation, tool) + 1, [...chain, `resource:${prefab}`], safety);
    }
    if (item.percent <= 0.1 && canCarry(observation, tool) && recipes[tool]?.can_build
      && ingredients(tool).every(ingredient => count(observation, ingredient.prefab) >= ingredient.amount + reserveAmount(ingredient.prefab))) {
      return build(tool, count(observation, tool) + 1, chain, safety);
    }
    const light = prepareWorkspace(work);
    if (light) return light;
    const extra = { deficits, ...(atNight ? { workspace: { x: work.x, z: work.z } } : {}) };
    if (String(observation.inventory?.equipped?.hands?.item_id) !== String(item.item_id)) return command('equip', { item_id: String(item.item_id) }, `Equip ${tool} to ${work.action.toLowerCase()} ${work.prefab}.`, extra);
    return command('work', { target_id: String(work.target_id) }, `${work.action} ${work.prefab}; collect its drops afterward.`, extra);
  }

  function build(requested, desired = 1, chain = [], safety = false) {
    const name = recipeName(requested);
    if (name === 'backpack') {
      const pickup = pickupBackpack(desired);
      if (pickup) return pickup;
    }
    const recipe = recipes[name];
    if (!recipe) return blocked(`Recipe ${name} is not available in the current client observation.`);
    if (recipe.supported === false) return blocked(`Recipe ${name} is known, but native crafting for it is not implemented yet.`);
    const product = recipe.product ?? name;
    if (recipe.structure && structures.some(structure => structure.prefab === product)) return null;
    if (!recipe.structure && count(observation, product) >= desired) return null;
    if (chain.includes(`recipe:${name}`) || chain.length > 12) return blocked(`Recipe dependency cycle while preparing ${name}.`);
    if (!ingredients(name).length) return blocked(`Recipe ${name} has no readable ingredient requirements.`);
    const nextChain = [...chain, `recipe:${name}`];
    const deficits = (recipe.buffered ? [] : ingredients(name)).map(ingredient => ({
      prefab: ingredient.prefab,
      amount: Math.max(0, ingredient.amount + (!safety && name !== 'torch' ? reserveAmount(ingredient.prefab) : 0) - count(observation, ingredient.prefab)),
    })).filter(ingredient => ingredient.amount > 0);
    for (const ingredient of deficits) {
      const plan = obtain(ingredient.prefab, count(observation, ingredient.prefab) + ingredient.amount, nextChain, safety);
      if (plan) return { ...plan, preparing: name, deficits };
    }
    if (!recipe.can_build) {
      if (recipe.needs_prototyper) {
        const requiredScience = Math.max(1, Number(recipe.technology?.SCIENCE) || 1);
        const machinePrefab = requiredScience >= 2 ? 'researchlab2' : 'researchlab';
        const machine = prioritizeReturn(structures.filter(structure => prototypers[structure.prefab] >= requiredScience), 'structure')[0];
        if (!machine && name !== machinePrefab) return build(machinePrefab, 1, nextChain, safety);
        if (machine && distance(machine, observation.player) > 3) {
          if (atNight && !holdingTorch) return blocked('Equip light before returning to the prototyping machine.');
          const length = distance(machine, observation.player);
          // Previously observed long routes need new local waypoints; do not
          // assume unseen terrain remains passable just because a base is known.
          if (length > 35) {
            const remembered = memory.navigation?.structures.find(structure => structure.prefab === machine.prefab
              && distance(structure, machine) < 1);
            const route = remembered && returnTo(remembered.anchor, `Return along observed ground to ${machine.prefab} to prototype ${name}.`, [],
              { kind: 'structure', target_id: String(remembered.target_id) });
            return route ?? blocked('The known prototyping machine has no connected observed return route; explore back toward it.');
          }
          const x = machine.x + (observation.player.x - machine.x) / length * 2;
          const z = machine.z + (observation.player.z - machine.z) / length * 2;
          return command('move_to', { x, z }, `Approach the known ${machine.prefab} to prototype ${name}.`);
        }
        const startup = memory.prototyper_startup;
        const newlyBuilt = startup && structuresIn(observation).find(structure =>
          prototypers[structure.prefab] >= requiredScience && String(structure.target_id) === startup.target_id
          && distance(structure, observation.player) <= 3);
        if (newlyBuilt && Number.isFinite(memory.observed_at)) {
          // Construction can be visible one exchange before the builder's
          // technology replica catches up. Only this verified transition gets
          // a short grace period; existing unavailable recipes still fail.
          if (memory.observed_at - startup.finished_at < 3000) {
            return waiting(`Wait for the newly built ${newlyBuilt.prefab === 'researchlab' ? 'science machine' : 'alchemy engine'} to enable ${name}.`);
          }
          return blocked(`The newly built ${newlyBuilt.prefab === 'researchlab' ? 'science machine' : 'alchemy engine'} did not enable ${name} within 3 seconds; inspect its technology and recipe requirements.`, { deficits });
        }
      }
      return blocked(`The native builder cannot currently craft ${name}; check its technology and recipe requirements.`, { deficits });
    }
    // Only establish stationary light when the next action really is a craft.
    // Missing ingredients and prototyper returns are travel, so preparing a
    // light before them would spend a torch and immediately abandon it.
    if (atNight && !safety && name !== 'torch') {
      const light = prepareWorkspace();
      if (light) return light;
    }
    const args = { recipe: name };
    if (recipe.structure && validPoint(recipe.placement)) Object.assign(args, { x: recipe.placement.x, z: recipe.placement.z });
    return command('craft', args, `Craft ${name} using the native builder.`, { preparing: name, deficits,
      ...(atNight && !safety && name !== 'torch' ? { workspace: { x: observation.player.x, z: observation.player.z } } : {}) });
  }

  function collectFood(reason, search = false) {
    const source = targets.find(target => pickupActions.has(target.action) && safeFoods.has(target.product)
      && canCarry(observation, target.product) && (search || target.distance <= opportunisticRadius));
    if (source) return { ...command('harvest', { target_id: String(source.target_id) }, reason), safety: 'food' };
    if (!search) return null;
    if (observation.inventory?.full && ![...safeFoods].some(prefab => canCarry(observation, prefab))) {
      return blocked('Inventory is full; make room for the food reserve before leaving on another outing.');
    }
    const remembered = returnToResource(target => pickupActions.has(target.action)
      && target.products.some(product => safeFoods.has(product)), 'food',
    [{ prefab: 'food_hunger', amount: Math.max(0, foodReserveHunger - carriedFoodHunger(observation)) }]);
    if (remembered) return { ...remembered, safety: remembered.safety ?? 'food' };
    const unsafe = observedTargets.find(target => pickupActions.has(target.action) && safeFoods.has(target.product)
      && threatOnApproach(observation, target));
    if (unsafe) return obstructionPlan(unsafe);
    return { ...explore(reason, [{ prefab: 'food_hunger', amount: foodReserveHunger - carriedFoodHunger(observation) }]), safety: 'food' };
  }

  function shoppingList() {
    const wanted = new Map(reserve.map(({ prefab, amount }) => [prefab, amount]));
    const recipesByProduct = new Map(Object.entries(recipes).filter(([, recipe]) => !recipe.structure && recipe.supported !== false)
      .map(([name, recipe]) => [recipe.product ?? name, name]));
    function requireProduct(prefab, amount, chain = []) {
      const before = wanted.get(prefab) ?? 0;
      wanted.set(prefab, before + amount);
      const newlyMissing = Math.max(0, before + amount - count(observation, prefab))
        - Math.max(0, before - count(observation, prefab));
      const name = recipesByProduct.get(prefab);
      if (!newlyMissing || !name || chain.includes(name) || chain.length >= 12) return;
      const batches = Math.ceil(newlyMissing / Math.max(1, recipes[name].amount ?? 1));
      for (const ingredient of ingredients(name)) requireProduct(ingredient.prefab, ingredient.amount * batches, [...chain, name]);
    }
    function requireRecipe(name, desired = 1) {
      const recipe = recipes[name];
      if (!recipe || recipe.buffered || (recipe.structure && structures.some(value => value.prefab === (recipe.product ?? name)))) return;
      if (recipe.needs_prototyper) {
        const science = Math.max(1, Number(recipe.technology?.SCIENCE) || 1);
        const prototype = science >= 2 ? 'researchlab2' : 'researchlab';
        if (prototype !== name && !structures.some(value => prototypers[value.prefab] >= science)) requireRecipe(prototype);
      }
      if (!recipe.structure) return requireProduct(recipe.product ?? name, desired);
      for (const ingredient of ingredients(name)) requireProduct(ingredient.prefab, ingredient.amount);
    }
    if (goal.type === 'gather') requireProduct(goal.product, Math.max(0, goal.count - (wanted.get(goal.product) ?? 0)));
    if (goal.type === 'craft') requireRecipe(recipeName(goal.recipe), goal.count ?? 1);
    if (goal.type === 'science_and_backpack') {
      requireRecipe('researchlab');
      if (!preparingMachineAndPack) requireRecipe('backpack');
    }
    if (goal.type === 'survive') {
      for (const [prefab, amount] of Object.entries(starterReserves)) wanted.set(prefab, Math.max(wanted.get(prefab) ?? 0, amount));
    }
    // A visible workable source tells us which tool will unlock missing goods.
    // Include its ingredients now, so a nearby flint pickup is not passed over
    // while an unrelated reserve is being filled.
    const tools = new Set(targets.filter(target => workActions.has(target.action)
      && [target.product, ...list(target.products)].some(product => count(observation, product) < (wanted.get(product) ?? 0)))
      .map(target => target.required_tool ?? toolForAction[target.action]));
    for (const tool of tools) {
      const held = availableItem(tool);
      if (!held) requireRecipe(tool);
      else if (held.percent <= 0.1) requireRecipe(tool, count(observation, tool) + 1);
    }
    return wanted;
  }

  function opportunisticPickup(wanted, normalPlan) {
    const source = targets.find(target => pickupActions.has(target.action) && target.distance <= opportunisticRadius
      && count(observation, target.product) < (wanted.get(target.product) ?? 0) && canCarry(observation, target.product)
      && (!atNight || holdingTorch || workspaceLit(observation, target)));
    if (!source || normalPlan?.command?.args?.target_id === String(source.target_id)) return normalPlan;
    return command('harvest', { target_id: String(source.target_id) },
      `Collect nearby ${source.product} for the current shopping list before continuing the journey.`, {
        deficits: [{ prefab: source.product, amount: wanted.get(source.product) - count(observation, source.product) }],
        opportunistic: true, ...(atNight && !holdingTorch ? { workspace: { x: source.x, z: source.z } } : {}),
      });
  }

  function opportunisticButterfly(foodHunger) {
    if (observation.world?.phase !== 'day'
      || !(foodHunger < foodReserveHunger || observation.player.health?.current < 150)
      || !canCarry(observation, 'butterflywings')) return null;
    const wings = targets.find(target => pickupActions.has(target.action) && target.product === 'butterflywings'
      && target.distance <= opportunisticRadius);
    if (wings) return command('harvest', { target_id: String(wings.target_id) }, 'Collect nearby butterfly wings for food and healing.');
    const butterfly = targets.find(target => target.prefab === 'butterfly' && target.attackable === true
      && target.distance <= opportunisticRadius);
    if (butterfly && (memory.butterfly_hunts ?? 0) < 2 && ['hambat', 'spear', 'axe', 'pickaxe', 'hammer'].some(availableItem)) {
      return { ...engage(butterfly, 'Catch a nearby butterfly for useful wings before resuming the resource goal.'), opportunistic_hunt: true };
    }
    return null;
  }

  function foodOuting(plan) {
    // Actual eating, food pickup, combat and light preparation retain priority.
    // While searching on foot, cheap supplies and useful wings need not be
    // walked past. Tool work and new worksite lighting are not outing detours.
    if (goal.type === 'hunt' && goal.product === 'meat' && Number.isInteger(goal.count) && goal.count > 0
      && (!plan.command || plan.command.verb === 'move_to')) {
      if (count(observation, 'meat') >= goal.count) return { status: 'succeeded', reason: `Inventory contains ${count(observation, 'meat')} meat from observed pickups.` };
      const hunt = obtain('meat', goal.count);
      const pickup = hunt?.command?.verb === 'harvest' && targets.find(target =>
        String(target.target_id) === hunt.command.args.target_id && target.product === 'meat');
      if (hunt?.combat_target || pickup) return hunt;
    }
    if (plan.command?.verb !== 'move_to') return plan;
    const pickup = opportunisticPickup(shoppingList(), plan);
    return pickup !== plan ? pickup : opportunisticButterfly(carriedFoodHunger(observation)) ?? plan;
  }

  function opportunisticWork(wanted, normalPlan) {
    if ((normalPlan.command?.verb !== 'move_to' && !normalPlan.before_move) || normalPlan.combat_target || normalPlan.detour) return normalPlan;
    const source = targets.find(target => ['CHOP', 'MINE'].includes(target.action) && validPoint(target)
      && distance(target, observation.player) <= opportunisticRadius
      && [target.product, ...list(target.products)].some(prefab => count(observation, prefab) < (wanted.get(prefab) ?? 0)
        && canCarry(observation, prefab))
      && (() => {
        const tool = target.required_tool ?? toolForAction[target.action];
        const owned = availableItem(tool);
        const readyTool = recipes[tool]?.can_build && recipes[tool].supported !== false && canCarry(observation, tool)
          && ingredients(tool).length && ingredients(tool).every(ingredient =>
            count(observation, ingredient.prefab) >= ingredient.amount + reserveAmount(ingredient.prefab));
        if (!owned && !readyTool) return false;
        if (!atNight) return true;
        if (workspaceLit(observation, target) && hasTorch(observation)) return true;
        // Optional work must never search for setup ingredients or place a
        // light solely to craft a tool before moving to a different worksite.
        if (!owned) return false;
        const toss = list(observation.player.skills).includes('wilson_torch_7') && usableTorches >= 2;
        const fire = recipes.campfire?.can_build && validPoint(recipes.campfire.placement)
          && ingredients('campfire').every(ingredient => count(observation, ingredient.prefab) >= ingredient.amount);
        return hasTorch(observation) && (toss || fire);
      })());
    if (!source) return normalPlan;
    const prefab = [source.product, ...list(source.products)].find(product =>
      count(observation, product) < (wanted.get(product) ?? 0) && canCarry(observation, product));
    const plan = workResource(source, prefab, wanted.get(prefab));
    return plan ? { ...plan, opportunistic_work: String(source.target_id) } : normalPlan;
  }

  // Torch fuel burns whenever equipped, including daytime and dusk. Stow it
  // before goal completion or another journey, not only when a tool is needed.
  if (holdingTorch && ['day', 'dusk'].includes(observation.world?.phase)) {
    return { ...command('unequip', { item_id: String(holdingTorch.item_id) },
      'Stow the torch in inventory during day and dusk to preserve its fuel.'), safety: 'stow_light' };
  }

  if (goal.type === 'retreat' && memory.combat_recovery) {
    const threat = list(observation.threats).find(target => !validPoint(target) || distance(target, observation.player) < 35);
    if (!threat) return { status: 'succeeded', reason: 'No currently observed threat remains within the escape range.' };
    if (!validPoint(threat)) return blocked('A current threat has no observed position for the combat escape.');
    return combatEscape(threat);
  }
  if (opponent && failureCount('attack', { target_id: String(opponent.target_id) }) >= 2) return combatEscape(opponent);

  const canCraftTorch = recipes.torch?.can_build && recipes.torch.supported !== false && ingredients('torch').length
    && ingredients('torch').every(ingredient => count(observation, ingredient.prefab) >= ingredient.amount);
  if (atNight && !hasTorch(observation) && !canCraftTorch) {
    const workspace = { x: observation.player.x, z: observation.player.z };
    if (workspaceLit(observation)) {
      if (opponent) return workspaceLit(observation, opponent)
        ? engage(opponent, 'Defend against the currently engaged opponent inside verified emergency light.', true)
        : combatEscape(opponent);
      if (holdingTorch) return command('unequip', { item_id: String(holdingTorch.item_id) },
        'Stow the partial torch once emergency stationary light is verified, preserving its remaining fuel.', { workspace });
      if (hungry(observation, 35) && foodItem(observation)) return command('eat',
        { item_id: String(foodItem(observation).item_id) }, 'Eat carried food while sheltering inside the verified light.',
        { safety: 'food', workspace });
      const missing = new Set(ingredients('torch').filter(ingredient => count(observation, ingredient.prefab) < ingredient.amount)
        .map(ingredient => ingredient.prefab));
      const local = targets.find(target => pickupActions.has(target.action) && workspaceLit(observation, target)
        && canCarry(observation, target.product) && (missing.has(target.product)
          || (carriedFoodHunger(observation) < foodReserveHunger && safeFoods.has(target.product))));
      if (local) return command('harvest', { target_id: String(local.target_id) },
        'Collect food or missing torch inputs without leaving the verified emergency light.',
        { workspace: { x: local.x, z: local.z } });
      return waiting('Remain inside the verified stationary light until dawn or fresh portable light is available.');
    }
    // A partial torch buys setup time, but never licenses exploration. Keep a
    // held positive-fuel torch rather than bouncing between low-fuel copies.
    if (!holdingTorch) {
      const partial = items(observation).filter(item => item.prefab === 'torch' && item.item_id && torchRemaining(item) > 0)
        .sort((a, b) => torchRemaining(b) - torchRemaining(a))[0];
      if (partial) return { ...command('equip', { item_id: String(partial.item_id) },
        'Use the remaining torch fuel to establish emergency stationary light.'), safety: 'light' };
    }
    const built = memory.emergency_campfire;
    if (built?.day === observation.world?.day) {
      if (opponent) return combatEscape(opponent);
      if (Number.isFinite(memory.observed_at) && Number.isFinite(built.finished_at)
        && memory.observed_at - built.finished_at < 3000) return waiting('Wait briefly for the built emergency campfire to report its light.');
      return blocked('The built emergency campfire no longer provides verified covering light; no safe portable reserve remains.');
    }
    const fire = recipes.campfire;
    if (holdingTorch && fire?.can_build && fire.supported !== false && validPoint(fire.placement)
      && distance(fire.placement, observation.player) <= 3 && ingredients('campfire').length
      && ingredients('campfire').every(ingredient => count(observation, ingredient.prefab) >= ingredient.amount)) {
      const obstruction = threatOnApproach(observation, fire.placement, opponent?.target_id);
      if (obstruction) return blocked(`The emergency campfire placement has an obstructed approach. ${threatReason(obstruction)}`);
      return { ...command('craft', { recipe: 'campfire', x: fire.placement.x, z: fire.placement.z },
        'Build one immediately affordable campfire under the remaining torch light, then shelter until dawn.',
        { combat_target: opponent?.target_id }), safety: 'light' };
    }
    if (opponent) return combatEscape(opponent);
    if (holdingTorch) return waiting('Keep the remaining torch lit; no affordable visible campfire placement or fresh torch is ready.');
    return blocked('It is dark with no positive-fuel torch, covering stationary light, or craftable fresh torch.');
  }

  // Light has a shorter failure window than hunger. Finish these actions before
  // any harvesting, work, or travel, including at the end of a successful goal.
  if (isNight(observation) && (!workspaceLit(observation) || !hasTorch(observation)
    || goal.type === 'retreat')) {
    const torch = items(observation).find(item => item.prefab === 'torch' && item.item_id
      && item.location !== 'equipped' && !item.equipped && torchRemaining(item) > 0.2);
    if (!holdingTorch || torchRemaining(holdingTorch) < 0.2) {
      if (torch) return { ...command('equip', { item_id: String(torch.item_id) }, 'Equip a torch before continuing in darkness.'), safety: 'light' };
      const plan = build('torch', count(observation, 'torch') + 1, [], true);
      if (plan) return { ...plan, safety: 'light' };
    }
  }

  if (goal.type === 'retreat') {
    const origin = observation.player;
    if (!validPoint(origin)) return blocked('Retreat requires a current player position.');
    const threats = list(observation.threats);
    if (threats.some(threat => !validPoint(threat))) return blocked('Retreat requires positions for all observed threats.');
    if (threats.every(threat => distance(origin, threat) >= 35)) {
      return { status: 'succeeded', reason: 'No observed threat is within the 35-unit observation range; retreat is complete.' };
    }
    const exits = retreatExits(observation, memory);
    const separation = destination => Math.min(...threats.map(threat => distance(destination, threat)));
    const gapClearance = destination => {
      const dx = destination.x - origin.x, dz = destination.z - origin.z;
      const lengthSquared = dx * dx + dz * dz;
      return Math.min(...threats.map(threat => {
        const along = Math.max(0, Math.min(1,
          ((threat.x - origin.x) * dx + (threat.z - origin.z) * dz) / lengthSquared));
        return Math.hypot(threat.x - origin.x - along * dx, threat.z - origin.z - along * dz);
      }));
    };
    exits.sort((a, b) => (a.retreat_route ? gapClearance(b) - gapClearance(a) : 0)
      || separation(b) - separation(a));
    if (!exits.length) return blocked('No currently observed retreat route has a clear exit from the nearby threats.');
    // Gap escape is available only in retreat mode; ordinary goals retain
    // their full danger corridor and proximity stop.
    return issue('move_to', { x: exits[0].x, z: exits[0].z }, exits[0].retreat_route
      ? 'Escape the surrounding threats through the widest observed clear gap.'
      : 'Retreat along observed ground away from nearby threats.', {
      safety: 'retreat', ...(exits[0].retreat_route ? { retreat_route: exits[0].retreat_route } : {}),
    });
  }

  if (goal.type === 'recover') {
    const targetHealth = goal.target_health ?? 100;
    if (!Number.isFinite(targetHealth) || targetHealth <= 0 || targetHealth > 150
      || !Number.isFinite(observation.player.health?.current)) return blocked('Recovery requires a current health value and a target between 1 and 150.');
    if (observation.player.health.current >= targetHealth) return { status: 'succeeded', reason: `Observed health ${observation.player.health.current} reached the recovery target ${targetHealth}.` };
    if (passiveFood) return { ...command('eat', { item_id: String(passiveFood.item_id) }, `Eat ${passiveFood.prefab} during health recovery; verify the resulting vitals.`), safety: 'food' };
  }

  if (opponent) return engage(opponent, memory.combat_recovery?.target_id === String(opponent.target_id)
    ? `Retry the same currently engaged ${opponent.prefab} once after native failure: ${memory.combat_recovery.error}`
    : `Clear the observed ${opponent.prefab} targeting or immediately blocking the player, then resume the current goal.`);

  if (hungry(observation, 35)) {
    const food = foodItem(observation);
    if (food) return { ...command('eat', { item_id: String(food.item_id) }, `Eat ${food.prefab} to maintain hunger.`), safety: 'food' };
    return foodOuting(collectFood('Hunger is low; collect food before continuing.', true));
  }
  if (observation.player.health?.current < 130) {
    const healing = edibleItems(observation).find(item => ['butterflywings', 'butter'].includes(item.prefab));
    if (healing) return { ...command('eat', { item_id: String(healing.item_id) }, 'Use carried butterfly food for healing before continuing.'), safety: 'food' };
  }

  let goalPlan;
  if (goal.type === 'hunt') {
    if (goal.product !== 'meat' || !Number.isInteger(goal.count) || goal.count < 1) return blocked('Hunt requires meat and a positive integer desired inventory count.');
    if (count(observation, 'meat') >= goal.count) return { status: 'succeeded', reason: `Inventory contains ${count(observation, 'meat')} meat from observed pickups.` };
    goalPlan = () => obtain('meat', goal.count);
  } else if (goal.type === 'gather') {
    if (typeof goal.product !== 'string' || !Number.isInteger(goal.count) || goal.count < 1) return blocked('Gather requires a product and a positive integer count.');
    if (count(observation, goal.product) >= goal.count) return { status: 'succeeded', reason: `Inventory contains ${count(observation, goal.product)} ${goal.product}.` };
    goalPlan = () => obtain(goal.product, goal.count);
  } else if (goal.type === 'craft') {
    const name = recipeName(goal.recipe);
    const recipe = recipes[name];
    const desired = goal.count ?? 1;
    if (!Number.isInteger(desired) || desired < 1) return blocked('Craft requires a positive integer count.');
    if (recipe?.structure && desired !== 1) return blocked('Structure goals support one observed structure at a time.');
    const product = recipe?.product ?? name;
    if ((recipe?.structure && structures.some(structure => structure.prefab === product))
      || (!recipe?.structure && count(observation, product) >= desired)) {
      return { status: 'succeeded', reason: recipe?.structure ? `${product} has been observed built.` : `Inventory contains ${count(observation, product)} ${product}.` };
    }
    if (name === 'backpack') {
      const pickup = pickupBackpack(desired);
      if (pickup) return pickup;
    }
    goalPlan = () => build(name, desired);
  } else if (goal.type === 'science_and_backpack') {
    const machine = structures.some(structure => structure.prefab === 'researchlab');
    const backpack = availableItem('backpack');
    if (machine && backpack && isEquipped('backpack')) return { status: 'succeeded', reason: 'A science machine has been observed and the backpack is equipped.' };
    const pickup = pickupBackpack();
    if (pickup) return pickup;
    goalPlan = () => {
      if (!machine) return build('researchlab');
      if (!backpack) return build('backpack');
      return command('equip', { item_id: String(backpack.item_id) }, 'Equip the backpack to complete the goal.');
    };
  } else if (goal.type === 'recover') {
    goalPlan = () => {
      const healingDrop = targets.find(target => pickupActions.has(target.action)
        && ['butterflywings', 'butter'].includes(target.product));
      if (healingDrop) return command('harvest', { target_id: String(healingDrop.target_id) }, 'Collect observed butterfly food for health recovery.');
      if (observation.world?.phase !== 'day') return waiting('Maintain food and light overnight; resume butterfly hunting in daylight.');
      const butterfly = targets.find(target => target.prefab === 'butterfly' && target.attackable === true
        && target.target_id && validPoint(target));
      if (butterfly) {
        const weapon = availableItem('axe') ?? availableItem('spear') ?? availableItem('pickaxe');
        if (!weapon) return build('axe');
        if (!isEquipped(weapon.prefab)) return command('equip', { item_id: String(weapon.item_id) }, `Equip ${weapon.prefab} for an ordinary butterfly hunt.`);
        return command('attack', { target_id: String(butterfly.target_id) }, 'Hunt the observed butterfly for natural healing drops.');
      }
      const route = returnToResource(target => target.products.some(product => ['butterflywings', 'butter'].includes(product)),
        'butterfly food', [{ prefab: 'butterflywings', amount: 1 }]);
      return route ?? explore('Look for butterflies or healing food during daylight.', []);
    };
  } else if (goal.type === 'scout') {
    if (goal.prefab !== 'spider') return blocked('Scout currently supports ordinary spiders only.');
    const target = [...list(observation.threats), ...observedTargets].find(entity => entity.prefab === 'spider'
      && entity.attackable === true && entity.target_id && validPoint(entity)
      && distance(entity, observation.player) >= 8 && distance(entity, observation.player) <= 35);
    if (target) return { status: 'succeeded', reason: 'An attackable ordinary spider is currently observed; decide whether to begin combat.',
      target: { target_id: String(target.target_id), prefab: target.prefab, x: target.x, z: target.z } };
    goalPlan = () => {
      const dens = list(observation.structures).filter(entity => entity.prefab === 'spiderden'
        && entity.target_id && validPoint(entity) && distance(entity, observation.player) <= 35
        && !list(memory.failed_scout_dens).includes(String(entity.target_id)))
        .sort((a, b) => distance(a, observation.player) - distance(b, observation.player));
      for (const den of dens) {
        const length = distance(den, observation.player);
        const extra = { scout_den: String(den.target_id) };
        if (length <= 13) return { ...waiting(observation.world?.phase === 'day'
          ? 'Wait near the visible spider den until dusk; maintain food and light while scouting.'
          : 'Wait near the visible spider den for an attackable ordinary spider.'), ...extra };
        const destination = { x: den.x + (observation.player.x - den.x) / length * 12,
          z: den.z + (observation.player.z - den.z) / length * 12 };
        if (list(memory.failed_moves).some(failed => distance(destination, failed) < 5)
          || threatOnApproach(observation, destination)) continue;
        return command('move_to', destination, 'Approach the visible spider den to a twelve-unit stand-off without attacking it.', extra);
      }
      const rememberedDens = prioritizeReturn(list(memory.navigation?.structures).filter(den => den.prefab === 'spiderden'
        && !list(memory.failed_scout_dens).includes(String(den.target_id))
        && !dens.some(current => String(current.target_id) === String(den.target_id))), 'structure');
      for (const den of rememberedDens) {
        const route = returnTo(den.anchor, 'Return along observed ground to look again for the last-seen spider den.', [],
          { kind: 'structure', target_id: String(den.target_id) });
        if (route && route.status !== 'blocked') return { ...route, scout_den: String(den.target_id) };
      }
      return explore('Look for an ordinary spider without initiating combat.', []);
    };
  } else if (goal.type === 'travel') {
    const points = list(goal.waypoints);
    if (points.length < 1 || points.length > 16 || points.some(point => !validPoint(point)
      || Math.abs(point.x) > 10000 || Math.abs(point.z) > 10000)) {
      return blocked('Travel requires 1–16 finite waypoints inside the native coordinate limits.');
    }
    for (let index = 1; index < points.length; index += 1) {
      if (distance(points[index - 1], points[index]) > 64) return blocked(`Waypoint ${index + 1} is more than 64 units from the previous waypoint; supply a shorter explored route.`);
    }
    const route = memory.travel ?? createTravelMemory(observation, goal);
    if (route.waypoints.length !== points.length || route.waypoints.some((point, index) => distance(point, points[index]) > 0.000001)) {
      return blocked('The supplied route differs from this task; start a new travel task.');
    }
    if (route.error) return blocked(route.error);
    const index = Math.min(route.cursor, points.length - 1);
    const waypoint = points[index];
    if (route.cursor === points.length && distance(observation.player, waypoint) <= 1) {
      return { status: 'succeeded', reason: 'Arrived at the final waypoint with immediate food and light needs handled.' };
    }
    if (distance(observation.player, waypoint) > 64) return blocked(`Waypoint ${index + 1} is more than 64 units from the player; supply a shorter explored route.`);
    goalPlan = () => {
      if (!hasTorch(observation)) {
        const light = build('torch', count(observation, 'torch') + 1, [], true);
        if (light) return { ...light, reason: `Prepare a usable torch before travel. ${light.reason}`, safety: 'light' };
      }
      return command('move_to', { x: waypoint.x, z: waypoint.z }, `Travel to waypoint ${index + 1} of ${points.length} along the supplied route.`);
    };
  } else {
    const until = goal.until_day ?? (memory.start_day ?? observation.world?.day) + 1;
    if (!Number.isInteger(until) || !Number.isFinite(observation.world?.day)) return blocked('A valid world day is required for a survival goal.');
    if (observation.world.day >= until && observation.world.phase === 'day') return { status: 'succeeded', reason: `Alive at daylight on day ${observation.world.day}.` };
    goalPlan = () => {
      const wanted = shoppingList();
      const useful = targets.find(target => (pickupActions.has(target.action) || workActions.has(target.action))
        && [target.product, ...list(target.products)].some(prefab => count(observation, prefab) < (wanted.get(prefab) ?? 0)
          && canCarry(observation, prefab)));
      if (useful) {
        const prefab = [useful.product, ...list(useful.products)].find(product => count(observation, product) < (wanted.get(product) ?? 0)
          && canCarry(observation, product));
        return obtain(prefab, wanted.get(prefab));
      }
      return waiting(`Food and light are maintained; no useful nearby work remains before daylight on day ${until}.`);
    };
  }

  // One immediately craftable light is essential. Additional reserves are a
  // shopping-list preference, so a missing twig does not hide nearby flint.
  // For early science, use already held materials for the pickaxe first. This
  // is never a flint-search detour and leaves the first torch's ingredients
  // intact. Dusk/night preparation retains priority over this preference.
  if (preparingMachineAndPack && observation.world?.phase === 'day' && usableTorches === 0
    && count(observation, 'pickaxe') === 0 && recipes.pickaxe?.can_build
    && ingredients('pickaxe').length && ingredients('torch').length) {
    const needed = new Map();
    for (const ingredient of [...ingredients('pickaxe'), ...ingredients('torch')]) {
      needed.set(ingredient.prefab, (needed.get(ingredient.prefab) ?? 0) + ingredient.amount);
    }
    if ([...needed].every(([prefab, amount]) => count(observation, prefab) >= amount)) {
      return command('craft', { recipe: 'pickaxe' },
        'Craft the ready pickaxe before the first torch, preserving the ingredients for immediate light.');
    }
  }
  let reservePlan;
  if (!atNight) {
    if (!recipes.torch && !hasTorch(observation)) return blocked('The client has not supplied the torch recipe needed for survival planning.');
    for (const ingredient of reserve) {
      const plan = obtain(ingredient.prefab, ingredient.amount, [], true);
      const torchIngredient = ingredients('torch').find(item => item.prefab === ingredient.prefab);
      const lightPreparation = usableTorches === 0 && torchIngredient && count(observation, ingredient.prefab) < torchIngredient.amount;
      if (plan) {
        const preparation = { ...plan, reason: `Reserve ${preparingMachineAndPack ? 'light and backpack' : 'torch'} materials. ${plan.reason}`,
          preparing: preparingMachineAndPack ? 'science_and_backpack' : 'torch', ...(lightPreparation ? { safety: 'light' } : {}) };
        if (lightPreparation) return preparation.command?.verb === 'move_to'
          ? opportunisticPickup(shoppingList(), preparation) : preparation;
        if (!canCarry(observation, ingredient.prefab)) continue;
        reservePlan ??= preparation;
      }
    }
    if (observation.world?.phase === 'dusk' && usableTorches < 2
      && ingredients('torch').length && ingredients('torch').every(ingredient => count(observation, ingredient.prefab) >= ingredient.amount)) {
      return { ...build('torch', count(observation, 'torch') + 1, [], true),
        reason: 'Craft the night torch reserve and keep it stowed until actual night.', safety: 'light' };
    }
  }
  const normalPlan = goalPlan() ?? blocked('The goal has no executable next step; inspect the observation.');
  const reserveTarget = reservePlan?.command?.verb === 'harvest'
    ? targets.find(target => String(target.target_id) === reservePlan.command.args.target_id) : null;
  const nearbyReserve = reserveTarget && reserveTarget.distance <= opportunisticRadius;
  // Optional reserves may be collected nearby, but must not redirect an
  // executable goal onto a distant resource return (or long harvest approach).
  // The first immediately craftable light was handled above independently.
  const preferredPlan = reservePlan && (nearbyReserve || !normalPlan.command) ? reservePlan : normalPlan;
  if (['travel', 'recover'].includes(goal.type)) return preferredPlan;
  // Choose a food outing before setting up optional work lighting. Otherwise a
  // toss can alternate with food-driven departure and immediate torch recovery.
  // Immediate darkness/low-fuel protection has already run above, and food's
  // own command still equips carried light before leaving a stationary source.
  const foodHunger = carriedFoodHunger(observation);
  if (foodHunger < foodReserveHunger) {
    const hunger = observation.player.hunger?.current;
    const needsOutingFood = Number.isFinite(hunger) && hunger + foodHunger <= 90;
    const food = collectFood(`Replenish the food reserve (${foodHunger.toFixed(1)} of ${foodReserveHunger} hunger carried).`, needsOutingFood);
    if (food) return foodOuting(food);
  }
  if (normalPlan.safety === 'light' && !normalPlan.before_move) return normalPlan;
  if (goal.type === 'scout') return preferredPlan;
  const butterfly = !['hunt', 'recover'].includes(goal.type) && opportunisticButterfly(foodHunger);
  if (butterfly) return butterfly;
  const wanted = shoppingList();
  const pickup = opportunisticPickup(wanted, preferredPlan);
  return pickup === preferredPlan ? opportunisticWork(wanted, preferredPlan) : pickup;
}
