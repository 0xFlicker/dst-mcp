import { carriedFoodHunger, neutralFoodHunger } from '../src/survival.mjs';

// Grade all resources on the same observed frame. Never infer an arrival kit
// from first sightings on earlier legs or expose item IDs in a replay.
const equipment = new Set(['footballhat', 'hambat', 'spear', 'lantern', 'torch', 'goldenaxe', 'goldenpickaxe']);
const supplies = ['cutgrass', 'twigs', 'lightbulb', 'pigskin', 'meat', 'livinglog', 'blue_cap',
  'green_cap', 'green_cap_cooked', 'blue_cap_cooked', 'butterflywings', 'butter', 'cutlichen', 'cave_banana', 'carrot',
  'berries', 'cookedmeat', 'pumpkin', 'wormlight_lesser', 'log'];
export function expeditionStock(observation) {
  const { inventory, player } = observation;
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
  };
}
