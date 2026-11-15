import { rememberedRoute } from './navigation.mjs';

// Goal planning runs beside the MCP server. Every action still goes through the
// client mod and the game's native validation; this module only uses observations.
const aliases = { science_machine: 'researchlab', log_suit: 'armorwood' };
const safeFoods = new Set(['carrot', 'carrot_cooked', 'berries', 'berries_cooked',
  'berries_juicy', 'berries_juicy_cooked', 'seeds', 'seeds_cooked', 'butterflywings', 'butter']);
const recoveryFoods = ['butter', 'butterflywings', 'carrot_cooked', 'carrot'];
const workActions = new Set(['CHOP', 'MINE', 'DIG']);
const pickupActions = new Set(['PICK', 'PICKUP']);
const toolForAction = { CHOP: 'axe', MINE: 'pickaxe', DIG: 'shovel' };
const maxVisited = 512;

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
const nightSoon = observation => isNight(observation)
  || (Number.isFinite(observation.world?.time_to_night) && observation.world.time_to_night <= 15)
  || (observation.world?.phase === 'dusk' && !Number.isFinite(observation.world?.time_to_night));
const hungry = (observation, threshold) => Number.isFinite(observation.player?.hunger?.current)
  ? observation.player.hunger.current <= threshold
  : Number.isFinite(observation.player?.hunger?.percent) && observation.player.hunger.percent <= threshold / 150;
const foodItem = observation => items(observation).find(item => safeFoods.has(item.prefab)
  && item.can_eat !== false && item.item_id && item.location !== 'equipped');
const recoveryFood = observation => recoveryFoods.map(prefab => items(observation).find(item => item.prefab === prefab
  && item.can_eat === true && item.item_id && item.location !== 'equipped')).find(Boolean);
const issue = (verb, args, reason, extra = {}) => ({ status: 'running', command: { verb, args }, reason, ...extra });
const blocked = (reason, extra = {}) => ({ status: 'blocked', reason, ...extra });
const waiting = reason => ({ status: 'waiting', reason });

// This is a clearance check of the proposed straight approach, not a global
// navigation proof: the native pathfinder may take a different route. Recheck
// live threats and damage while actions run.
function threatOnApproach(observation, destination) {
  const origin = observation.player;
  if (!validPoint(origin) || !validPoint(destination)) return null;
  const dx = destination.x - origin.x, dz = destination.z - origin.z;
  const lengthSquared = dx * dx + dz * dz;
  return list(observation.threats).find(threat => {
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

function danger(observation, { retreat = false, recovery = false } = {}) {
  const health = observation.player?.health;
  if (Number.isFinite(health?.current) && health.current <= 0) return 'The player must be alive.';
  // Healing is necessary at low health. Recovery selects food and neutral
  // butterflies only; its close-threat and approach guards still apply.
  if (!retreat && !recovery && ((Number.isFinite(health?.current) && health.current <= 35)
    || (Number.isFinite(health?.percent) && health.percent <= 0.2))) {
    return 'Health is too low for autonomous gathering; take control or move to safety.';
  }
  if (retreat) return null;
  const threat = list(observation.threats).find(entity => Number.isFinite(entity.distance) && entity.distance <= 8);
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
export function survivalInterrupt(observation, { retreat = false, recovery = false, destination, retreatRoute } = {}) {
  const dangerReason = danger(observation, { retreat, recovery });
  if (dangerReason) return { reason: dangerReason, terminal: true, kind: 'danger' };
  const torch = heldTorch(observation);
  if (nightSoon(observation) && (!torch || torchRemaining(torch) < 0.12)) {
    return { reason: 'Pause work to prepare or replace night lighting.', kind: 'light' };
  }
  // Pursuers may follow behind a valid escape. Replan only when new positions
  // make the remaining segment approach a threat or cross another threat's
  // corridor. Endpoint separation is required for new legs, not every frame
  // of a leg already being followed by a moving pursuer.
  if (retreat && destination && !safeRetreatRoute(observation, destination, false, retreatRoute)) {
    return { reason: 'Threat positions changed; stop and choose a new outward retreat route.', kind: 'route' };
  }
  if (!retreat && hungry(observation, 15) && foodItem(observation)) {
    return { reason: 'Pause work to eat before hunger becomes critical.', kind: 'food' };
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
    ...(memory.travel ? { travel: { ...memory.travel, waypoints: memory.travel.waypoints.map(point => ({ ...point })) } } : {}),
  };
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
    if (action.args?.target_id) next.failed_targets.push(String(action.args.target_id));
    if (action.verb === 'move_to' && validPoint(action.args)) next.failed_moves.push({ x: action.args.x, z: action.args.z });
    next.failures[failureKey(action)] = (next.failures[failureKey(action)] ?? 0) + 1;
  } else if (action.status === 'succeeded') {
    delete next.failures[failureKey(action)];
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
  const plan = planSurvivalStep(observation, goal, memory);
  if (goal?.type !== 'travel') return plan;
  const route = memory.travel ?? createTravelMemory(observation ?? {}, goal);
  let cursor = route.cursor;
  const last = route.waypoints.at(-1);
  if (cursor === route.waypoints.length && validPoint(last) && validPoint(observation?.player)
    && distance(last, observation.player) > 1) cursor -= 1;
  return { ...plan, waypoint_index: cursor < route.waypoints.length ? cursor + 1 : null,
    remaining: route.waypoints.length - cursor, waypoint_count: route.waypoints.length };
}

function planSurvivalStep(observation, goal, memory = {}) {
  if (!observation || observation.observation_failed) return blocked('A valid client observation is required.');
  if (observation.lifecycle !== 'in_game' || !observation.player) return blocked('The player must be alive and in the game.');
  if (observation.player.controls_enabled === false) return blocked('Player controls are unavailable; close blocking menus.');
  if (observation.inventory?.active_item) return blocked('Put away the active cursor item before autonomous play.');
  const passiveFood = goal?.type === 'recover' ? recoveryFood(observation) : null;
  const dangerReason = danger(observation, { retreat: goal?.type === 'retreat', recovery: goal?.type === 'recover' });
  if (dangerReason) return blocked(dangerReason);
  if (observation.player.busy) return waiting('Waiting for the native action animation to finish.');
  if (!goal || !['gather', 'craft', 'science_and_backpack', 'survive', 'travel', 'scout', 'retreat', 'recover'].includes(goal.type)) return blocked('Unknown survival goal.');

  const recipes = observation.recipes ?? {};
  const failedTargets = new Set(list(memory.failed_targets).map(String));
  const observedTargets = list(observation.targets).filter(target => !failedTargets.has(String(target.target_id)))
    .sort((a, b) => (a.distance ?? Infinity) - (b.distance ?? Infinity));
  const targets = observedTargets.filter(target => !threatOnApproach(observation, target));
  const structures = knownStructures(observation, memory);
  const holdingTorch = heldTorch(observation);
  const atNight = isNight(observation);
  const ingredients = name => list(recipes[recipeName(name)]?.ingredients)
    .filter(ingredient => typeof ingredient.prefab === 'string' && Number.isFinite(ingredient.amount) && ingredient.amount > 0);
  // Prepare the first torch AND a replacement before dusk. A single unheld
  // torch is the first light, not evidence that replacement light is reserved.
  const usableTorches = items(observation).filter(item => item.prefab === 'torch' && torchRemaining(item) > 0.2)
    .reduce((total, item) => total + (item.count ?? 1), 0);
  const reserveTorchCopies = Math.max(0, 2 - usableTorches);
  const preparingMachineAndPack = goal.type === 'science_and_backpack'
    && !structures.some(structure => structure.prefab === 'researchlab') && count(observation, 'backpack') === 0;
  const reserveTotals = new Map();
  for (const ingredient of [
    ...ingredients('torch').map(ingredient => ({ ...ingredient, amount: ingredient.amount * reserveTorchCopies })),
    ...(preparingMachineAndPack ? ingredients('backpack') : []),
  ]) reserveTotals.set(ingredient.prefab, (reserveTotals.get(ingredient.prefab) ?? 0) + ingredient.amount);
  const reserve = [...reserveTotals].map(([prefab, amount]) => ({ prefab, amount }));
  const reserveAmount = prefab => reserve.reduce((total, ingredient) => total + (ingredient.prefab === prefab ? ingredient.amount : 0), 0);
  const availableItem = prefab => items(observation).find(item => item.prefab === prefab && item.item_id);
  const isEquipped = prefab => equipped(observation).some(item => item.prefab === prefab);
  const failureCount = (verb, args) => memory.failures?.[failureKey({ verb, args })] ?? 0;

  function command(verb, args, reason, extra = {}) {
    if (failureCount(verb, args) >= 2) return blocked(`Repeated ${verb} failure; inspect the game before retrying.`, extra);
    const threat = threatOnApproach(observation, args);
    if (threat) return blocked(threatReason(threat), extra);
    return issue(verb, args, reason, extra);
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
    if (threat) return blocked(`Cannot safely pick up the observed backpack. ${threatReason(threat)}`);
    return command('harvest', { target_id: String(backpack.target_id) },
      'Pick up the currently observed backpack before spending materials on another.');
  }

  function returnTo(anchor, reason, deficits = [], returnTarget) {
    const route = memory.navigation && rememberedRoute(memory.navigation, observation.player, anchor);
    if (!route || list(memory.failed_moves).some(point => distance(point, route) < 1)) return null;
    if (atNight && !holdingTorch) return blocked('Equip light before returning along a remembered route.', { deficits });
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
        if (chain.includes(`recipe:${tool}`) || nightSoon(observation)) continue;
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
    if (atNight && !holdingTorch) return blocked('It is night and no torch is equipped; exploration would leave known light.', { deficits });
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
      return blocked(`${reason} ${threat ? threatReason(threat) : 'No new locally visible, passable route is available.'}`, { deficits });
    }
    return command('move_to', { x: candidates[0].x, z: candidates[0].z }, `${reason} Explore a visible route.`, { deficits });
  }

  function obtain(prefab, desired, chain = [], safety = false) {
    const missing = Math.max(0, desired - count(observation, prefab));
    if (!missing) return null;
    const deficits = [{ prefab, amount: missing }];
    if (observation.inventory?.full && count(observation, prefab) === 0) {
      return blocked(`Inventory is full; make room for ${prefab}.`, { deficits });
    }
    const source = targets.find(target => pickupActions.has(target.action)
      && (target.product === prefab || list(target.products).includes(prefab)));
    if (source) {
      if (atNight && !holdingTorch && observation.player.in_light !== true) {
        return blocked(`It is dark; cannot safely gather ${prefab} without light.`, { deficits });
      }
      return command('harvest', { target_id: String(source.target_id) }, `Collect ${prefab} (${missing} still needed).`, { deficits });
    }
    const recipe = Object.entries(recipes).find(([name, value]) => !value.structure && (value.product ?? name) === prefab)?.[0];
    if (recipe && !chain.includes(`recipe:${recipe}`)) return build(recipe, desired, chain, safety);
    const work = targets.find(target => workActions.has(target.action)
      && (target.product === prefab || list(target.products).includes(prefab)));
    if (work) {
      if (nightSoon(observation)) return waiting(`Keep the torch equipped overnight; resume ${work.action.toLowerCase()} work in daylight.`);
      const tool = work.required_tool ?? toolForAction[work.action];
      const item = availableItem(tool);
      if (!item) {
        if (chain.includes(`recipe:${tool}`)) return explore(`Loose ${prefab} is needed before crafting ${tool}.`, deficits);
        return build(tool, 1, [...chain, `resource:${prefab}`], safety);
      }
      if (!isEquipped(tool)) return command('equip', { item_id: String(item.item_id) }, `Equip ${tool} to ${work.action.toLowerCase()} ${work.prefab}.`, { deficits });
      return command('work', { target_id: String(work.target_id) }, `${work.action} ${work.prefab}; collect its drops afterward.`, { deficits });
    }
    const unsafeSource = observedTargets.find(target => (pickupActions.has(target.action) || workActions.has(target.action))
      && (target.product === prefab || list(target.products).includes(prefab)) && threatOnApproach(observation, target));
    if (unsafeSource) return blocked(`Cannot safely approach ${prefab}. ${threatReason(threatOnApproach(observation, unsafeSource))}`, { deficits });
    const route = returnToResource(target => target.products.includes(prefab), prefab, deficits, chain, safety);
    if (route) return route;
    return explore(`No collectable ${prefab} is currently observed.`, deficits);
  }

  function build(requested, desired = 1, chain = [], safety = false) {
    const name = recipeName(requested);
    if (name === 'backpack') {
      const pickup = pickupBackpack(desired);
      if (pickup) return pickup;
    }
    const recipe = recipes[name];
    if (!recipe) return blocked(`Recipe ${name} is not available in the current client observation.`);
    const product = recipe.product ?? name;
    if (recipe.structure && structures.some(structure => structure.prefab === product)) return null;
    if (!recipe.structure && count(observation, product) >= desired) return null;
    if (nightSoon(observation) && !safety && name !== 'torch') return waiting(`Keep light through the night; resume crafting ${name} in daylight.`);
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
        const machine = prioritizeReturn(structures.filter(structure => structure.prefab === 'researchlab'), 'structure')[0];
        if (!machine && name !== 'researchlab') return build('researchlab', 1, nextChain, safety);
        if (machine && distance(machine, observation.player) > 3) {
          if (atNight && !holdingTorch) return blocked('Equip light before returning to the science machine.');
          const length = distance(machine, observation.player);
          // Previously observed long routes need new local waypoints; do not
          // assume unseen terrain remains passable just because a base is known.
          if (length > 35) {
            const remembered = memory.navigation?.structures.find(structure => structure.prefab === 'researchlab'
              && distance(structure, machine) < 1);
            const route = remembered && returnTo(remembered.anchor, `Return along observed ground to the science machine to prototype ${name}.`, [],
              { kind: 'structure', target_id: String(remembered.target_id) });
            return route ?? blocked('The known science machine has no connected observed return route; explore back toward it.');
          }
          const x = machine.x + (observation.player.x - machine.x) / length * 2;
          const z = machine.z + (observation.player.z - machine.z) / length * 2;
          return command('move_to', { x, z }, `Approach the known science machine to prototype ${name}.`);
        }
      }
      return blocked(`The native builder cannot currently craft ${name}; check its technology and recipe requirements.`, { deficits });
    }
    const args = { recipe: name };
    if (recipe.structure && validPoint(recipe.placement)) Object.assign(args, { x: recipe.placement.x, z: recipe.placement.z });
    return command('craft', args, `Craft ${name} using the native builder.`, { preparing: name, deficits });
  }

  // Light has a shorter failure window than hunger. Finish these actions before
  // any harvesting, work, or travel, including at the end of a successful goal.
  if (nightSoon(observation)) {
    const torch = items(observation).find(item => item.prefab === 'torch' && item.item_id
      && item.location !== 'equipped' && !item.equipped && torchRemaining(item) > 0.2);
    if (!holdingTorch || torchRemaining(holdingTorch) < 0.2) {
      if (torch) return { ...command('equip', { item_id: String(torch.item_id) }, 'Equip a torch before continuing in darkness.'), safety: 'light' };
      const readyIngredients = ingredients('torch');
      if (atNight && observation.player.in_light !== true && !holdingTorch
        && readyIngredients.some(ingredient => count(observation, ingredient.prefab) < ingredient.amount)) {
        return blocked('It is dark and there are not enough materials for a torch; immediate player intervention is needed.');
      }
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

  if (hungry(observation, 35)) {
    const food = foodItem(observation);
    if (food) return { ...command('eat', { item_id: String(food.item_id) }, `Eat ${food.prefab} to maintain hunger.`), safety: 'food' };
    const source = targets.find(target => pickupActions.has(target.action) && safeFoods.has(target.product));
    if (source) return { ...command('harvest', { target_id: String(source.target_id) }, `Collect ${source.product} for food.`), safety: 'food' };
    const rememberedFood = returnToResource(target => pickupActions.has(target.action)
      && target.products.some(product => safeFoods.has(product)), 'food', [{ prefab: 'food', amount: 1 }]);
    if (rememberedFood) return { ...rememberedFood, safety: rememberedFood.safety ?? 'food' };
    const unsafeFood = observedTargets.find(target => pickupActions.has(target.action) && safeFoods.has(target.product)
      && threatOnApproach(observation, target));
    if (unsafeFood) return blocked(`Observed food has no clear approach. ${threatReason(threatOnApproach(observation, unsafeFood))}`);
    return { ...explore('Hunger is low and no basic food is observed.', [{ prefab: 'food', amount: 1 }]), safety: 'food' };
  }

  let goalPlan;
  if (goal.type === 'gather') {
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
      const foodCount = items(observation).filter(item => safeFoods.has(item.prefab) && item.can_eat !== false)
        .reduce((total, item) => total + (item.count ?? 1), 0);
      if (!atNight && foodCount < 3) {
        const source = targets.find(target => pickupActions.has(target.action) && safeFoods.has(target.product));
        if (source) return command('harvest', { target_id: String(source.target_id) }, 'Gather a small food reserve for the night.');
      }
      return waiting(`Maintain food and torch until daylight on day ${until}.`);
    };
  }

  // During daylight prepare light before a resource search can carry us into
  // dusk. Only native recipe amounts determine these reserves.
  if (!atNight) {
    if (!recipes.torch && !hasTorch(observation)) return blocked('The client has not supplied the torch recipe needed for survival planning.');
    for (const ingredient of reserve) {
      const plan = obtain(ingredient.prefab, ingredient.amount, [], true);
      const torchIngredient = ingredients('torch').find(item => item.prefab === ingredient.prefab);
      const lightPreparation = usableTorches === 0 && torchIngredient && count(observation, ingredient.prefab) < torchIngredient.amount;
      if (plan) return { ...plan, reason: `Reserve ${preparingMachineAndPack ? 'light and backpack' : 'torch'} materials. ${plan.reason}`,
        preparing: preparingMachineAndPack ? 'science_and_backpack' : 'torch', ...(lightPreparation ? { safety: 'light' } : {}) };
    }
  }
  return goalPlan() ?? blocked('The goal has no executable next step; inspect the observation.');
}
