import { stationRoute } from './station-route.mjs';

export const prototypers = { researchlab: 1, researchlab2: 2 };
const observationRadius = 35;
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);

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
    if (!recipe || recipe.known || recipe.buffered || !ready(name) || recipe.supported === false) continue;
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
