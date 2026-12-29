// Stock ceilings apply to short collection detours. A shopping goal can still
// request a larger amount and intentionally send Wilson out to find it.
export const products = ['twigs', 'cutgrass', 'flint', 'log', 'rocks', 'nitre', 'goldnugget', 'carrot', 'pumpkin', 'berries', 'berries_juicy', 'seeds', 'petals', 'pigskin', 'meat',
  'smallmeat', 'cookedsmallmeat', 'cookedmeat', 'butterflywings', 'butter', 'boards', 'cutstone', 'transistor', 'livinglog', 'green_cap', 'blue_cap', 'cutlichen', 'cave_banana', 'lightbulb', 'charcoal', 'monstermeat', 'nightmarefuel', 'cactus_meat', 'cactus_meat_cooked', 'panflute'];

export const defaultStandingOrders = Object.freeze({ twigs: 24, cutgrass: 33, flint: 20, log: 20, rocks: 20,
  carrot: 40, meat: 'unlimited', pigskin: 'unlimited', goldnugget: 'unlimited', nightmarefuel: 'unlimited', panflute: 1 });
export const defaultSources = Object.freeze({ pighead: true, pighouse: false, green_mushroom: 'pick', blue_mushroom: 'pick' });
export const mushroomPickPhase = Object.freeze({ green_mushroom: 'dusk', blue_mushroom: 'night' });
export const mushroomProducts = Object.freeze({ green_mushroom: 'green_cap', blue_mushroom: 'blue_cap' });

// Underground, the lighting phase stays at night even during a mushroom's
// daylight or dusk cycle. An unknown opening cannot authorize a return trip.
export function mushroomPhase(world) {
  return world?.shard === 'caves' ? world.cave_phase : world?.phase;
}

// Estimate the extra walk from the current position through the source and on to the waypoint.
export function shoppingCost(player, site, waypoint, goal = {}) {
  const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
  const radius = goal.x ?? 8;
  const priority = goal.z ?? 1;
  const walk = distance(player, site);
  if (!Number.isFinite(walk) || walk > radius || site.approach?.reachable === false) return null;
  const extra = Number.isFinite(waypoint?.x) && Number.isFinite(waypoint?.z)
    ? Math.max(0, walk + distance(site, waypoint) - distance(player, waypoint)) : walk;
  if (extra > 8) return null;
  return { radius, priority, extra_distance: extra, score: priority / (1 + extra / radius) };
}

export function collectionOrders({ standing_orders, sources, mob_policy } = {}) {
  return { ...(mob_policy ? { mob_policy } : {}), standing_orders: { ...defaultStandingOrders, ...standing_orders }, sources: { ...defaultSources, ...sources } };
}

export function belowStandingLimit(orders, product, count, yieldCount = 1) {
  const ceiling = orders?.[product] ?? defaultStandingOrders[product] ?? 0;
  return ceiling === 'unlimited' || count + yieldCount <= ceiling;
}

// Recheck every fresh observation, including when a previously open mushroom
// has closed. The action requested from Lua must still match the live affordance.
export function orderedSource(target, sources = defaultSources) {
  const rule = sources[target.prefab] ?? defaultSources[target.prefab];
  if (target.prefab === 'pighouse' || target.prefab === 'pighead') return rule ? target : null;
  const cap = mushroomProducts[target.prefab];
  if (!cap) return target;
  if (rule === 'pick') return target.action === 'PICK' ? target : null;
  if (rule === 'dig' && (target.action === 'DIG' || target.work_actions?.includes('DIG'))) {
    return { ...target, action: 'DIG', product: cap, products: [cap], required_tool: 'shovel' };
  }
  return null;
}

// A remembered patch supplies a location. Its old action describes a past
// phase. Only a fresh observation passed to orderedSource can authorize work.
export function rememberedSource(target, sources = defaultSources, world) {
  const cap = mushroomProducts[target.prefab];
  if (!cap) return orderedSource(target, sources);
  const rule = sources[target.prefab] ?? defaultSources[target.prefab];
  if (rule === 'dig') return { ...target, action: 'DIG', required_tool: 'shovel' };
  if (rule !== 'pick' || mushroomPhase(world) !== mushroomPickPhase[target.prefab]
    || target.closed_on_day != null && target.closed_on_day === world?.day) return null;
  return { ...target, action: 'PICK', required_tool: undefined };
}
