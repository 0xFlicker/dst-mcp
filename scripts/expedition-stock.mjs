import { carriedFoodHunger, neutralFoodHunger } from '../src/survival.mjs';

// Grade all resources on the same observed frame. Never infer an arrival kit
// from first sightings on earlier legs or expose item IDs in a replay.
const equipment = new Set([
  'footballhat', 'molehat', 'ruinshat', 'armorwood', 'armorruins',
  'hambat', 'ruins_bat', 'spear',
  'lantern', 'torch', 'yellowamulet', 'yellowstaff', 'orangestaff', 'greenstaff',
  'panflute', 'goldenaxe', 'goldenpickaxe',
]);
const supplies = [
  'cutgrass', 'twigs', 'lightbulb', 'pigskin', 'meat', 'livinglog',
  'blue_cap', 'green_cap', 'green_cap_cooked', 'blue_cap_cooked',
  'butterflywings', 'butter', 'cutlichen', 'cave_banana', 'carrot',
  'berries', 'cookedmeat', 'pumpkin', 'wormlight', 'wormlight_lesser', 'log',
  'goldnugget', 'mole', 'molehat', 'panflute', 'nightmarefuel', 'thulecite',
  'yellowamulet', 'yellowstaff', 'ruins_bat', 'ruinshat', 'armorruins', 'minotaurhorn',
];

function sanitizeBeard(beard) {
  if (!beard || typeof beard !== 'object') return null;
  const counts = {};
  for (const [prefab, qty] of Object.entries(beard.counts ?? {})) {
    if (Number.isFinite(qty) && qty > 0) counts[prefab] = qty;
  }
  const items = Array.isArray(beard.items)
    ? beard.items.map(item => ({
      prefab: item.prefab,
      count: item.count ?? 1,
      freshness: item.perish_percent,
    }))
    : [];
  return { counts, items };
}

export function expeditionStock(observation) {
  const { inventory, player } = observation ?? {};
  if (!inventory?.counts || !Array.isArray(inventory.items) || !player) return null;
  return {
    hp: player.health?.current, hunger: player.hunger?.current, sanity: player.sanity?.current,
    packed_hunger: carriedFoodHunger(observation),
    neutral_hunger: neutralFoodHunger(observation),
    buffered_campfire: observation.recipes?.campfire?.buffered,
    supplies: Object.fromEntries(supplies.map(key => [key,
      (inventory.counts[key] ?? 0) + (inventory.beard?.counts?.[key] ?? 0)])),
    kit: inventory.items.filter(item => equipment.has(item.prefab)).map(item => ({
      prefab: item.prefab, equipped: item.location === 'equipped', percent: item.percent,
      freshness: item.perish_percent, damage: item.weapon_damage,
    })),
    beard: sanitizeBeard(inventory.beard),
  };
}
