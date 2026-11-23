// Stock ceilings apply to short collection detours. A shopping goal can still
// request a larger amount and intentionally send Wilson out to find it.
export const recipes = ['torch', 'lantern', 'cookpot', 'axe', 'pickaxe', 'goldenaxe', 'goldenpickaxe', 'researchlab', 'backpack', 'shovel', 'rope', 'armorwood', 'spear', 'campfire',
  'researchlab2', 'hammer', 'boards', 'cutstone', 'transistor', 'hambat', 'footballhat', 'transmute_goldnugget', 'transmute_rocks', 'nightmare_timepiece'];
export const products = ['twigs', 'cutgrass', 'flint', 'log', 'rocks', 'nitre', 'goldnugget', 'carrot', 'berries', 'berries_juicy', 'seeds', 'pigskin', 'meat',
  'butterflywings', 'butter', 'boards', 'cutstone', 'transistor', 'livinglog', 'green_cap', 'blue_cap', 'cutlichen', 'cave_banana', 'lightbulb', 'charcoal', 'monstermeat'];

export const defaultStandingOrders = Object.freeze({ twigs: 24, cutgrass: 33, flint: 20, log: 20, rocks: 20,
  meat: 'unlimited', pigskin: 'unlimited', goldnugget: 'unlimited' });
export const defaultSources = Object.freeze({ pighead: true, pighouse: false, green_mushroom: 'pick', blue_mushroom: 'pick' });
export const mushroomPickPhase = Object.freeze({ green_mushroom: 'dusk', blue_mushroom: 'night' });
export const mushroomProducts = Object.freeze({ green_mushroom: 'green_cap', blue_mushroom: 'blue_cap' });

export function collectionOrders({ standing_orders, sources } = {}) {
  return { standing_orders: { ...defaultStandingOrders, ...standing_orders }, sources: { ...defaultSources, ...sources } };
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
  if (rule !== 'pick' || world?.phase !== mushroomPickPhase[target.prefab]
    || target.closed_on_day != null && target.closed_on_day === world?.day) return null;
  return { ...target, action: 'PICK', required_tool: undefined };
}
