import { stationRoute } from './station-route.mjs';
import { recipeBatch } from './recipe-batch.mjs';

export const prototypers = { researchlab: 1, researchlab2: 2 };
const observationRadius = 35;
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);

// Before the first science stop, share one inventory across the machine,
// basic prototypes and the entire engine tree. A saved board, cut stone
// or rope can pay for exactly one part of the visit.
export function scienceVisit({ recipes, pending, held, available, machine, backpack, gathered }) {
  const goals = [];
  if (machine && !recipes.researchlab?.buffered) goals.push({ recipe: 'researchlab' });
  if (backpack && !held('backpack')) goals.push({ recipe: 'backpack' });
  for (const [name, total] of pending) {
    if (!['shovel', 'armorwood', 'spear', 'hammer', 'researchlab2'].includes(name)
      && !(name === 'footballhat' && gathered?.has('boards') && pending.has('researchlab2'))) continue;
    const recipe = recipes[name];
    if (!recipe || recipe.buffered) continue;
    const count = total - held(recipe.product ?? name);
    if (count > 0) goals.push({ recipe: name, count });
  }
  return { goals, batch: recipeBatch(recipes, goals, available, gathered) };
}

// Fund the primary prototype first. Related prototypes can share the search
// for its raw materials. Take on other ingredients only while a safe source
// is visible. Treat recipes competing for a scarce ingredient together.
export function planStationTrip({ name, desired, recipes, pending, held, available, urgent, nearbySource }) {
  const primary = { recipe: name, count: Math.max(desired, pending.get(name) ?? 0) };
  const level = recipes[name].technology.SCIENCE;
  const billFor = goals => recipeBatch(recipes, goals.map(g => ({
    recipe: g.recipe, count: g.count - held(recipes[g.recipe].product ?? g.recipe),
  })), available);
  const first = billFor([primary]);
  if (first.unavailable) return null;
  const families = new Map();
  for (const [other, total] of pending) {
    const r = recipes[other];
    if (other === name || !r || r.known || r.buffered || r.structure || r.supported === false
      || !(r.technology?.SCIENCE > 0 && r.technology.SCIENCE <= level)
      || held(r.product ?? other) >= total) continue;
    const materials = recipeBatch(recipes, [{ recipe: other }], () => 0);
    if (materials.unavailable) continue;
    const key = JSON.stringify([...materials.raw.keys()].sort());
    if (!families.has(key)) families.set(key, []);
    families.get(key).push({ recipe: other, count: total });
  }
  const goals = [primary];
  let batch = first;
  for (const family of families.values()) {
    const combined = billFor([...goals, ...family]);
    const detour = combined.missing.some(({ prefab, amount }) => {
      const alreadyNeeded = batch.missing.find(m => m.prefab === prefab)?.amount ?? 0;
      return amount > alreadyNeeded && (urgent || (!first.raw.has(prefab) && !nearbySource(prefab)));
    });
    if (!detour) { goals.push(...family); batch = combined; }
  }
  return goals.length > 1 || primary.count > desired ? { goals, batch } : null;
}

// During an open-ended search, only travel for multiple prototypes that can
// already be paid for. Once the first output is observed, finish that visit.
export function fundedStationTrip({ recipes, pending, held, available, level, continuing }) {
  const outstanding = goals => goals.filter(g => held(recipes[g.recipe]?.product ?? g.recipe) < g.count);
  if (continuing?.length) {
    const goals = outstanding(continuing);
    if (goals.length) {
      const batch = recipeBatch(recipes, goals.map(g => ({ recipe: g.recipe,
        count: g.count - held(recipes[g.recipe]?.product ?? g.recipe) })), available);
      if (!batch.unavailable && !batch.missing.length) return { goals: continuing, batch };
    }
  }
  for (const [name, desired] of pending) {
    const r = recipes[name];
    if (!r || r.structure || r.known || r.buffered || r.supported === false
      || !(r.technology?.SCIENCE > 0 && r.technology.SCIENCE <= level) || held(r.product ?? name) >= desired) continue;
    const trip = planStationTrip({ name, desired, recipes, pending, held, available, urgent: true });
    if (trip?.goals.length > 1 && !trip.batch.missing.length) return trip;
  }
  return null;
}

export function fitsPrototypeTrip(remaining, batch, recipes, inventory) {
  const free = inventory.free_slots ?? (inventory.full ? 0 : Infinity);
  const needed = g => g.count - (inventory.counts[recipes[g.recipe].product ?? g.recipe] ?? 0);
  if (free >= remaining.reduce((n, g) => n + needed(g), 0)) return true;
  // With a tight pack, only credit slots we know the builder will empty.
  // Refinements may temporarily occupy slots before the final products.
  if (batch.crafts.length) return false;
  const spent = new Map();
  let outputs = 0;
  for (const g of remaining) {
    const recipe = recipes[g.recipe];
    for (let n = 0; n < needed(g); n += recipe.amount || 1) {
      for (const { prefab, amount } of recipe.ingredients) spent.set(prefab, (spent.get(prefab) ?? 0) + amount);
      const emptied = (inventory.items ?? []).filter(i => ['inventory', 'backpack'].includes(i.location)
        && spent.has(i.prefab) && spent.get(i.prefab) >= inventory.counts[i.prefab]).length;
      if (++outputs > free + emptied) return false;
    }
  }
  return true;
}

// The first observation radius is the price we give up in scarce materials
// for a fresh machine. For a nearby ingredient add its actual round trip.
function localScienceCost({ observation, targets, available, canCarry, tool, unsafe }) {
  const recipe = observation.recipes.researchlab;
  if (!recipe?.placement || recipe.supported === false || distance(recipe.placement, observation.player) > 12
    || unsafe(observation.player, recipe.placement)) return Infinity;
  if (recipe.buffered) return 0;
  const gold = recipe.ingredients.find(item => item.prefab === 'goldnugget');
  if (!gold || recipe.ingredients.some(item => item !== gold && available(item.prefab) < item.amount)) return Infinity;
  if (available('goldnugget') >= gold.amount) return recipe.can_build ? observationRadius : Infinity;
  if (!canCarry('goldnugget')) return Infinity;
  function sourceCost(product, missing) {
    if (!canCarry(product)) return Infinity;
    let cost = 0;
    for (const target of targets) {
      if (target.approach?.reachable !== true || !Number.isFinite(target.distance)) continue;
      if (target.product !== product && !target.products?.includes(product)) continue;
      if (target.action === 'MINE' && !tool('pickaxe')) continue;
      if (!['PICKUP', 'MINE'].includes(target.action)) continue;
      cost += 2 * target.distance;
      if (--missing <= 0) return cost;
    }
    return Infinity;
  }
  let cost = sourceCost('goldnugget', gold.amount - available('goldnugget'));
  const conversion = observation.recipes.transmute_goldnugget;
  if (conversion?.product === 'goldnugget' && !conversion.needs_prototyper && conversion.supported !== false
      && conversion.ingredients?.length === 1 && conversion.ingredients[0].prefab === 'nitre') {
    const batches = Math.ceil((gold.amount - available('goldnugget')) / (conversion.amount || 1));
    const missing = conversion.ingredients[0].amount * batches - available('nitre');
    const nitre = missing > 0 ? sourceCost('nitre', missing) : (conversion.can_build ? 0 : Infinity);
    cost = Math.min(cost, nitre);
  }
  return observationRadius + cost;
}

export function choosePrototyper({ requiredScience, stations, observation, memory, targets, available, canCarry, tool, unsafe, hardObstruction }) {
  const suitable = stations.filter(station => prototypers[station.prefab] >= requiredScience);
  const current = (observation.structures ?? []).find(station => prototypers[station.prefab] >= requiredScience
    && distance(station, observation.player) <= 3 && station.approach?.reachable !== false);
  if (current) return { kind: 'present', station: current };

  const bestRoute = reject => {
    let best;
    for (const station of suitable) {
      const route = stationRoute(memory.navigation, observation, station, { failedMoves: memory.failed_moves, unsafe: reject });
      if (route && (!best || (route.kind !== best.route.kind ? route.kind === 'route' : route.distance < best.route.distance))) {
        best = { kind: 'return', station, route };
      }
    }
    return best;
  };
  const engine = observation.recipes.researchlab2;
  const engineReady = engine?.buffered && engine.placement && distance(engine.placement, observation.player) <= 12
    && !unsafe(observation.player, engine.placement);
  const localRecipe = engineReady || requiredScience >= 2 ? 'researchlab2' : 'researchlab';
  const cost = engineReady ? 0 : localRecipe === 'researchlab'
    ? localScienceCost({ observation, targets, available, canCarry, tool, unsafe }) : Infinity;
  // If no clear option or low-cost replacement exists, the execution planner
  // may detour around or clear a manageable spider on a witnessed first leg.
  const best = bestRoute(unsafe) ?? (!Number.isFinite(cost) && hardObstruction ? bestRoute(hardObstruction) : null);
  const comparison = { station: best?.station ?? suitable[0], route_cost: best?.route.distance ?? null,
    local_cost: Number.isFinite(cost) ? cost : null };
  // A clear, short walk preserves even a prebuilt station for a later outing.
  if (best?.route.kind === 'route' && best.route.distance <= observationRadius) return { ...comparison, ...best };
  if (!best && !engineReady && requiredScience >= 2 && suitable.length) {
    return { ...comparison, kind: 'blocked' };
  }
  if (!best || cost < best.route.distance) {
    return { ...comparison, kind: 'build', recipe: localRecipe };
  }
  return { ...comparison, ...best };
}

// Resolve station logistics only for a real departure. Never tear down a base
// station, an unowned station, or a just-placed lab while a local craft is ready.
export function packForDeparture({ plan, observation, targets, available, canCarry, tool, unsafe, pendingRecipes, navigation }) {
  const returnAnchor = plan.navigation?.anchor ?? plan.return_target?.anchor;
  const distantDestination = plan.exploration?.destination ?? (returnAnchor != null
    ? navigation?.nodes.find(node => node.id === returnAnchor) : null);
  const destination = plan.command?.verb === 'move_to' ? (distantDestination ?? plan.command.args)
    : ['work', 'harvest'].includes(plan.command?.verb) && targets.find(t => String(t.target_id) === plan.command.args.target_id);
  if (!destination || plan.detour || plan.combat_target || observation.world.phase === 'night') return null;
  const station = (observation.structures ?? []).find(t => t.prefab === 'researchlab' && t.packable === true
    && t.approach?.reachable === true && distance(t, observation.player) <= 6 && distance(t, destination) > 12 && !unsafe(t));
  if (!station) return null;
  const recipes = observation.recipes;
  const ready = name => recipes[name]?.can_build && recipes[name].ingredients?.every(i => available(i.prefab) >= i.amount);
  if (recipes.researchlab?.buffered || recipes.researchlab2?.buffered) return null;
  for (const name of pendingRecipes ?? []) {
    const recipe = recipes[name];
    if (!recipe || recipe.known || recipe.buffered || !ready(name) || recipe.supported === false
      || recipe.technology?.SCIENCE > prototypers.researchlab) continue;
    if (name === 'researchlab2') return { verb: 'precraft', args: { recipe: name },
      reason: 'Pre-craft the ready alchemy engine before leaving science range.' };
    if (!recipe.structure && !(observation.inventory.counts[recipe.product ?? name] > 0) && canCarry(recipe.product ?? name)) {
      return { verb: 'craft', args: { recipe: name }, reason: `Prototype the ready ${name} before leaving the field station.` };
    }
  }
  if (!recipes.researchlab?.ingredients?.length) return null;
  const hammer = tool('hammer');
  const hammerCost = hammer ? [] : recipes.hammer?.ingredients;
  if (!hammer && (!hammerCost || !ready('hammer') || !canCarry('hammer'))) return null;
  // The replicated remaining fraction is rounded to whole percentage points.
  // A standard 75-use hammer at 6% has at least four swings left.
  if (hammer && !(hammer.percent >= 0.06)) return null;
  // An intact station returns ceil(half) of each normal recipe ingredient.
  // Keep enough room for the verified drops and enough material to rebuild.
  let pickupSlots = 0;
  for (const { prefab, amount } of recipes.researchlab.ingredients) {
    const hammerAmount = hammerCost?.find(i => i.prefab === prefab)?.amount ?? 0;
    if (!canCarry(prefab) || available(prefab) < Math.floor(amount / 2) + hammerAmount) return null;
    const stackRoom = (observation.inventory.items ?? []).filter(i => i.prefab === prefab)
      .reduce((total, i) => total + Math.max(0, (i.max_stack ?? i.count) - i.count), 0);
    if (stackRoom < Math.ceil(amount / 2)) pickupSlots++;
  }
  if (Number.isFinite(observation.inventory.free_slots)
    && observation.inventory.free_slots < pickupSlots + (hammer ? 0 : 1)) return null;
  if (!hammer) return { verb: 'craft', args: { recipe: 'hammer' }, reason: 'Craft the hammer for the field station and later pigskin gathering.' };
  if (String(observation.inventory.equipped?.hands?.item_id) !== String(hammer.item_id)) {
    return { verb: 'equip', args: { item_id: String(hammer.item_id) }, reason: 'Equip the hammer before packing the temporary science machine.' };
  }
  return { verb: 'work', args: { target_id: String(station.target_id), pack_station: true },
    reason: 'Hammer the temporary science machine before leaving this worksite.' };
}
