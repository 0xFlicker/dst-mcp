import { belowStandingLimit, collectionOrders, mushroomProducts, orderedSource, rememberedSource, shoppingCost } from './orders.mjs';
import { lookupFrontierBonus, resolveFindPoiSpec } from './map-predictor.mjs';
import { bulbYield, forageNearStairs, caveScouts, caveScoutSighting, caveSearchInterest, witnessedStairs } from './cave-forage.mjs';
import { recipeBatch } from './recipe-batch.mjs';
import { crossesCollider, landmarkSearchNeed, rememberedRoute, stationRoute } from './station-route.mjs';
import { choosePrototyper, fitsPrototypeTrip, fundedStationTrip, packForDeparture, planStationTrip, prototypers, scienceVisit } from './station-policy.mjs';
import { surveyBaseSites, surveyScienceSites } from './base-site.mjs';
import { chooseDropApproach } from './drop-route.mjs';
import { confirmedLabyrinthContact, guardianContact, guardianOnApproach, labyrinthStep } from './labyrinth.mjs';
import { searchSector, surveyRegion, currentFrontier, guardSiteOnApproach, guardSiteAt, hazardAtLanding, isIdleFrog, idleFrogClearance, isIdleResidentPig, mobileHazardOnApproach, recentMermHitOnApproach, isSurfaceClockwork, surfaceClockworkOnApproach, activeSurfaceSpiderDens, spiderDenOnApproach, worldNavigationKey, meatPrey } from './navigation.mjs';

// Goal planning runs beside the MCP server. Every action still goes through the
// client mod and the game's native validation; this module only uses observations.
const aliases = { science_machine: 'researchlab', alchemy_engine: 'researchlab2', log_suit: 'armorwood' };
const safeFoods = new Set(['carrot', 'carrot_cooked', 'berries', 'berries_cooked',
  'berries_juicy', 'berries_juicy_cooked', 'seeds', 'seeds_cooked', 'butterflywings', 'butter', 'meatballs', 'smallmeat', 'cookedsmallmeat', 'cookedmeat', 'meat',
  'cave_banana', 'cave_banana_cooked', 'cactus_meat_cooked', 'pumpkin', 'pumpkin_cooked']);
export const resourceNeed = prefab => prefab === 'food_hunger' || safeFoods.has(prefab) ? 'food' : prefab;
const caveFoods = new Set(['blue_cap', 'cutlichen']);
const forageFood = (observation, prefab) => safeFoods.has(prefab)
  || observation.world?.shard === 'caves' && caveFoods.has(prefab)
    && (prefab !== 'blue_cap' || (count(observation, 'blue_cap') < 8 && (canSpendSanity(observation, -15) || hungry(observation, 15) || (observation.player?.health?.current ?? 150) <= 105)));
const recoveryFoods = ['butter', 'butterflywings', 'carrot_cooked', 'carrot'];
const workActions = new Set(['CHOP', 'MINE', 'DIG', 'HAMMER']);
const pickupActions = new Set(['PICK', 'PICKUP']);
const upgradedTool = { axe: 'goldenaxe', pickaxe: 'goldenpickaxe' };
const toolForAction = { CHOP: 'axe', MINE: 'pickaxe', DIG: 'shovel', HAMMER: 'hammer' };
const pigskinLandmarks = new Set(['pighouse', 'pighead']);
export const avoidedMobs = new Set(['frog', 'pigguard']);
export const passageMobs = new Set(['killerbee', 'merm', 'worm']);
export function passesOrdinarySpiders(goal, memory = {}) {
  if (!goal || goal.type === 'retreat' || goal.prefab === 'spider' || ['monstermeat', 'silk', 'spidergland'].includes(goal.product)) return false;
  return memory.autumn_progression || ['travel', 'explore', 'scout', 'forage_near_stairs', 'find_poi'].includes(goal.type);
}

function withoutOrdinarySpiders(observation) {
  const threats = list(observation?.threats);
  // Ignore the passive den's hostile tag for native passage, just as the
  // planner does. Active dens still have their separate dusk/night corridor.
  const passing = t => t.prefab === 'spider' || t.prefab === 'spiderden' && t.disposition === 'ignore'
    && observation.local_control?.passage && observation.world?.shard === 'surface' && !t.targeting_player && !t.attacking;
  return threats.some(passing) ? { ...observation, threats: threats.filter(t => !passing(t)) } : observation;
}
const ruinsMobs = new Set(['crawlinghorror', 'terrorbeak', 'crawlingnightmare', 'nightmarebeak', 'ruinsnightmare',
  'knight', 'knight_nightmare', 'bishop', 'bishop_nightmare', 'rook', 'rook_nightmare']);
export const isRuinsThreat = threat => ruinsMobs.has(threat.prefab);
// Native passage owns mobile threats. A pursuing mob may be absent from
// strategic threats and still be close enough to catch the next food stop.
const cavePursuit = observation => observation.world?.shard === 'caves' && observation.local_control?.passage
  && list(observation.mobs).some(m => !m.dead && m.targeting_player);
export const isCaveScout = goal => goal?.type === 'scout' && Object.hasOwn(caveScouts, goal.prefab);
const provenSoloDefense = new Set(['crawlinghorror', 'terrorbeak', 'knight', 'bishop']);
export const manageableMobs = new Set(['spider', 'spider_warrior', 'hound', 'firehound', 'icehound', 'pigman']);
export const rlManageableMobs = new Set([
  'spider', 'spider_warrior', 'spider_hider', 'spider_spitter', 'spider_dropper',
  'tallbird', 'beefalo', 'pigman', 'pigguard',
  'hound', 'firehound', 'icehound',
  'merm', 'mermguard', 'bee', 'killerbee', 'frog', 'butterfly', 'mole', 'catcoon',
  'bunnyman', 'slurtle', 'snurtle', 'worm', 'monkey',
  'knight', 'knight_nightmare', 'bishop', 'bishop_nightmare', 'rook', 'rook_nightmare',
  'crawlinghorror', 'crawlingnightmare', 'terrorbeak', 'nightmarebeak', 'ruinsnightmare',
  'bat', 'slurper',
]);
const isOrdinaryMonkey = entity => entity?.prefab === 'monkey'
  && entity.nightmare_corrupted !== true && entity.nightmare !== true;
const isRlManageableMob = entity => rlManageableMobs.has(entity?.prefab) && !isOrdinaryMonkey(entity);
const combatArmorPrefabs = new Set([
  'footballhat', 'armorwood', 'ruinshat', 'armorruins', 'armormarble',
  'armorgrass', 'armorsnurtleshell', 'wathgrithrhat', 'armordragonfly',
  'armorskeleton', 'hivehat',
]);
export const hasUsableArmor = observation => {
  const listed = items(observation);
  if (listed.some(item => combatArmorPrefabs.has(item.prefab) && item.percent !== 0)) return true;
  const counts = observation.inventory?.counts;
  if (!counts) return false;
  for (const prefab of combatArmorPrefabs) {
    if ((counts[prefab] ?? 0) > 0 && !listed.some(item => item.prefab === prefab && item.percent === 0)) {
      return true;
    }
  }
  return false;
};
const unarmoredAvoidMobs = new Set([
  'merm', 'mermguard', 'tallbird', 'beefalo', 'pigguard', 'werepig',
  'knight', 'bishop', 'rook', 'knight_nightmare', 'bishop_nightmare', 'rook_nightmare',
  'spider_dropper', 'spider_spitter', 'worm',
  'killerbee', 'bunnyman', 'terrorbeak', 'nightmarebeak', 'crawlinghorror',
  'crawlingnightmare', 'ruinsnightmare', 'slurper',
]);
const surfaceNonClearMobs = new Set([
  'tallbird', 'beefalo', 'merm', 'mermguard', 'killerbee', 'bee',
  'bunnyman', 'pigman', 'pigguard', 'werepig', 'frog',
  'knight', 'bishop', 'rook', 'knight_nightmare', 'bishop_nightmare', 'rook_nightmare',
]);
export function canRlEngageThreat(observation, entity, { proactive = false } = {}) {
  if (!isRlManageableMob(entity) || entity?.prefab === 'minotaur' || entity?.attackable !== true || entity?.target_id == null) {
    return false;
  }
  // Surface clockworks (bishop/knight/rook) are never on the shopping list;
  // always detour or escape instead of fighting them.
  if (isSurfaceClockwork(observation, entity)) return false;
  if (avoidedMobs.has(entity.prefab)) return false;
  // Never fight heavy/dangerous mobs or werepigs without usable armor.
  if (!hasUsableArmor(observation) && (unarmoredAvoidMobs.has(entity.prefab) || entity.werepig === true)) {
    return false;
  }
  // Never proactively pick fights with non-shopping-list surface mobs just to clear a nearby twig/flint.
  if (proactive && observation.world?.shard === 'surface' && surfaceNonClearMobs.has(entity.prefab)) {
    return false;
  }
  return true;
}
const useNativeRl = memory => memory?.combat_backend === 'native_lua' || memory?.combat_backend === 'native_cuda';
const useRlCombat = memory => memory?.combat_backend === 'rl' || memory?.combat_backend === 'lua' || useNativeRl(memory);

/**
 * Actor-Side Risk Advisor feedback evaluator for `dst_native_v1.2`.
 * Uses strictly zero-cheat client policy outputs (`p_win`, `p_death_5s`, `expected_dmg_5s`)
 * to trigger a seamless `EvadeEscape` pivot when sustained lethal risk is detected.
 */
export function evaluateNativeRiskAdvisor(observation, memory) {
  const pol = observation?.native_rl?.last_rl_policy;
  if (!pol || typeof pol !== 'object') {
    return { evade: false, strikes: memory?.risk_advisor_strikes ?? 0, risk: null };
  }
  const pWin = Number(pol.p_win);
  const pDeath = Number(pol.p_death_5s);
  const expDmg = Number(pol.expected_dmg_5s);
  if (!Number.isFinite(pWin) || !Number.isFinite(pDeath) || !Number.isFinite(expDmg)) {
    return { evade: false, strikes: memory?.risk_advisor_strikes ?? 0, risk: null };
  }
  const hp = observation?.player?.health?.current;
  const highRisk = pDeath >= 0.45
    || (pWin <= 0.25 && expDmg >= 45)
    || (pDeath >= 0.30 && Number.isFinite(hp) && hp <= 60);
  const safeNow = pDeath < 0.15 && (!Number.isFinite(hp) || hp > 65);
  let strikes = memory?.risk_advisor_strikes ?? 0;
  if (highRisk) strikes += 1;
  else if (safeNow) strikes = 0;
  if (memory) memory.risk_advisor_strikes = strikes;
  const risk = { p_win: pWin, p_death_5s: pDeath, expected_dmg_5s: expDmg };
  if (strikes >= 2) {
    return {
      evade: true,
      strikes,
      risk,
      reason: `Risk Advisor triggered EvadeEscape (p_death_5s=${pDeath.toFixed(2)}, p_win=${pWin.toFixed(2)}, exp_dmg_5s=${expDmg.toFixed(1)}).`,
    };
  }
  return { evade: false, strikes, risk };
}
const maxVisited = 512;
const foodReserveHunger = 75;
const preventiveFoodTrip = 32; // One native travel leg to the lookout and on to the food.
const opportunisticRadius = 8;
const moleBaitWaitMs = 20_000;
const preyDrop = { butterfly: 'butterflywings', mole: 'smallmeat', catcoon: 'meat' };
function canStrikeMole(observation, prey) {
  const hand = observation.inventory?.equipped?.hands;
  return prey?.prefab === 'mole' && (!hand || hand.prefab === 'lantern');
}
function availablePrey(observation, memory, t) {
  return Object.hasOwn(preyDrop, t.prefab) && t.attackable === true && reachableTarget(t)
    && canCarry(observation, preyDrop[t.prefab])
    && !list(memory.short_hunts).includes(String(t.target_id))
    && (memory.mob_policy?.targets?.[t.target_id] ?? memory.mob_policy?.prefabs?.[t.prefab] ?? t.disposition ?? 'hostile') === 'hostile';
}
function shortPrey(observation, memory = {}) {
  return list(observation.targets).filter(t => t.distance <= opportunisticRadius && availablePrey(observation, memory, t)
    && (t.prefab !== 'butterfly' || (memory.butterfly_hunts ?? 0) < 2))
    .sort((a,b) => a.distance-b.distance || String(a.target_id).localeCompare(String(b.target_id)))[0];
}
const passingPickupRadius = 2.5;
const landmarkProducts = { pighouse: ['pigskin', 'boards', 'cutstone'], pighead: ['pigskin', 'twigs'],
  livingtree: ['livinglog'], livingtree_halloween: ['livinglog'] };

const list = value => Array.isArray(value) ? value : [];
const actionableThreats = observation => list(observation.threats).filter(t => !isIdleResidentPig(t));
const recipeName = name => aliases[name] ?? name;
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const validPoint = point => Number.isFinite(point?.x) && Number.isFinite(point?.z);
const reachableTarget = target => target.approach?.reachable !== false;
function crossesObservedGap(observation, destination) {
  const p = observation.player;
  const dx = destination.x - p.x, dz = destination.z - p.z, lengthSquared = dx*dx + dz*dz;
  if (!lengthSquared) return false;
  return list(observation.map_samples).some(sample => {
    if (sample.native_route && distance(sample, destination) <= 2) return true;
    if (sample.passable !== false) return false;
    const along = ((sample.x-p.x)*dx + (sample.z-p.z)*dz) / lengthSquared;
    return along > 0 && along < 1 && Math.hypot(sample.x-p.x-along*dx, sample.z-p.z-along*dz) <= 1;
  });
}
const count = (observation, prefab) => Math.max(0, Number(observation.inventory?.counts?.[prefab]) || 0);
const items = observation => list(observation.inventory?.items);
const equipped = observation => Object.values(observation.inventory?.equipped ?? {}).filter(Boolean);
const lightFuel = item => Number.isFinite(item?.percent) ? item.percent : 1;
const portablePrefab = prefab => prefab === 'torch' || prefab === 'lantern';
const portableLights = observation => items(observation).filter(item => portablePrefab(item.prefab) && item.item_id && lightFuel(item) > 0);
const hasPortableLight = observation => portableLights(observation).length > 0;
const travelLight = observation => portableLights(observation).sort((a, b) =>
  Number(b.prefab === 'lantern' && lightFuel(b) > 0.2) - Number(a.prefab === 'lantern' && lightFuel(a) > 0.2)
  || lightFuel(a) - lightFuel(b))[0];
const healthyLight = observation => portableLights(observation).some(item => lightFuel(item) > 0.2);
const heldLight = observation => equipped(observation).find(item => portablePrefab(item.prefab) && lightFuel(item) > 0);
const surfaceMoonlight = observation => observation.world?.shard === 'surface' && observation.world?.phase === 'night'
  && observation.world.full_moon === true && observation.player?.in_light === true;
// The surface clock advances underground too. It cannot certify a lit cave route.
const needsLight = observation => observation.world?.shard === 'caves' || observation.world?.phase === 'night' && !surfaceMoonlight(observation);
const surfaceDaylight = observation => observation.world?.shard !== 'caves'
  && (['day', 'dusk'].includes(observation.world?.phase) || surfaceMoonlight(observation));

function daylightStow(observation, light) {
  if (!light || !surfaceDaylight(observation)) return null;
  if (observation.inventory?.full !== true && observation.inventory?.free_slots !== 0) {
    return { verb: 'unequip', args: { item_id: String(light.item_id) } };
  }
  const tool = items(observation).find(item => item.location === 'inventory' && item.item_id != null && item.percent !== 0
    && ['axe', 'goldenaxe', 'pickaxe', 'goldenpickaxe', 'shovel', 'hammer', 'spear', 'hambat'].includes(item.prefab));
  return tool ? { verb: 'equip', args: { item_id: String(tool.item_id) } } : null;
}
const hungry = (observation, threshold) => Number.isFinite(observation.player?.hunger?.current)
  ? observation.player.hunger.current <= threshold
  : Number.isFinite(observation.player?.hunger?.percent) && observation.player.hunger.percent <= threshold / (observation.player.hunger.max || 150);
function spareSanity(observation, floor = 0.30) {
  const sanity = observation.player?.sanity;
  if (!(sanity?.percent > 0) || !Number.isFinite(sanity.current)) return 0;
  return Math.max(0, sanity.current - floor * sanity.current / sanity.percent);
}
function canSpendSanity(observation, cost) {
  return !(cost < 0) || spareSanity(observation) >= -cost;
}
function usableFood(observation, item) {
  if (item.can_eat !== true || !(item.hunger_value > 0)
    || !(item.health_value >= 0) || !Number.isFinite(item.sanity_value)) return false;
  return canSpendSanity(observation, item.sanity_value) || hungry(observation, 15);
}
const edibleItems = observation => items(observation).filter(item => (safeFoods.has(item.prefab) || usableFood(observation, item))
  && item.can_eat !== false && item.perish_percent !== 0 && item.item_id && item.location !== 'equipped');
function hungerRations(observation) {
  const critical = hungry(observation, 15);
  const beard = list(observation.inventory?.beard?.items).filter(item =>
    item.item_id && safeFoods.has(item.prefab) && item.hunger_value > 0 && item.perish_percent !== 0
    && canCarry(observation, item.prefab, item.count ?? 1)).map(item => ({ ...item, location: 'beard' }));
  const lots = [...edibleItems(observation), ...beard].filter(item => item.prefab !== 'monstermeat'
    && !(item.health_value < 0) && (item.hunger_value == null || item.hunger_value > 0)
    && (critical || canSpendSanity(observation, item.sanity_value)));
  let reserve = 2;
  return lots.sort((a,b) => expiresFirst(b,a)).flatMap(item => {
    const total = item.count ?? 1;
    const keep = item.prefab === 'meat' ? Math.min(total, reserve) : 0;
    reserve -= keep;
    const available = total > keep ? [{ ...item, count: total - keep }] : [];
    if (critical && keep) available.push({ ...item, count: keep, reserved: true });
    return available;
  });
}
const spoilsSoon = item => Number.isFinite(item.perish_days) ? item.perish_days <= 1
  : Number.isFinite(item.perish_percent) && item.perish_percent <= 0.2;
const expiresFirst = (a, b) => (a.perish_days ?? Infinity) - (b.perish_days ?? Infinity)
  || (a.perish_percent ?? 1) - (b.perish_percent ?? 1);
// Count a separate ration supply for long crossings. Keep the bat ingredients,
// healing items and emergency light available even after those meals.
function neutralHunger(rations) {
  return rations.reduce((sum, item) => item.sanity_value >= 0 && item.hunger_value > 0 && !item.reserved
    && !['blue_cap', 'butter', 'butterflywings', 'wormlight_lesser'].includes(item.prefab)
    ? sum + item.hunger_value * (item.count ?? 1) : sum, 0);
}
export function neutralFoodHunger(observation) {
  return neutralHunger(hungerRations(observation));
}
// Wait for room for the next neutral serving even when a smaller stale bite
// fits now. Otherwise a near-full Wilson can spend five sanity every minute.
function caveMealBudget(observation, rations = hungerRations(observation)) {
  if (observation.world?.shard !== 'caves' || hungry(observation, 15)
    || !rations.some(item => item.sanity_value >= 0 && item.hunger_value > 0)) return Infinity;
  if (neutralHunger(rations) >= foodReserveHunger) return 0;
  return Math.max(0, spareSanity(observation) - 40);
}
function mealToEat(observation) {
  const hunger = observation.player?.hunger;
  if (!hunger) return;
  const max = hunger.max > 0 ? hunger.max : hunger.percent > 0 && hunger.current > 0 ? hunger.current / hunger.percent : 150;
  const current = hunger.current ?? hunger.percent * max;
  const room = max - current;
  if (!(room > 0)) return;
  const low = hungry(observation, 35), critical = hungry(observation, 15);
  const health = observation.player?.health;
  const healthy = health?.percent >= 0.95 || health?.current >= 145;
  const keepForHealing = item => healthy && item.health_value >= 8 && !spoilsSoon(item);
  const excess = item => Math.max(0, (item.hunger_value ?? 0) - room);
  const available = hungerRations(observation);
  const budget = caveMealBudget(observation, available);
  const rations = available.filter(item => !(item.sanity_value < 0) || -item.sanity_value <= budget);
  // Leave room for a perishing meal instead of repeatedly filling it with fresh snacks.
  const saveRoom = !low && rations.some(item => spoilsSoon(item) && item.hunger_value > room && item.hunger_value <= max);
  return rations.filter(item => {
    if (!low && !spoilsSoon(item) && (saveRoom || current > 0.9 * max)) return false;
    if (!Number.isFinite(item.hunger_value)) return low;
    return item.hunger_value > 0 && (item.hunger_value <= room + 1e-7 || critical);
  }).sort((a, b) =>
    Number(Boolean(a.reserved)) - Number(Boolean(b.reserved))
    || Number(!Number.isFinite(a.hunger_value)) - Number(!Number.isFinite(b.hunger_value))
    || excess(a) - excess(b)
    || Number(spoilsSoon(b)) - Number(spoilsSoon(a))
    || (spoilsSoon(a) && expiresFirst(a, b))
    || Number(keepForHealing(a)) - Number(keepForHealing(b))
    || Math.min(0, b.sanity_value ?? 0) - Math.min(0, a.sanity_value ?? 0)
    || expiresFirst(a, b)
    || (b.hunger_value ?? 0) - (a.hunger_value ?? 0))[0];
}
// Price whole servings against one shared sanity budget. A stack can contain
// several meals even when only the first would leave Wilson above the floor.
// Keep emergency meals available, and never bank a future sanity gain.
export function carriedFoodHunger(observation) {
  let budget = hungry(observation, 15) ? Infinity : spareSanity(observation);
  let total = 0;
  const cost = item => Math.max(0, -(item.sanity_value ?? 0));
  const rations = hungerRations(observation).filter(item => item.hunger_value > 0);
  rations.sort((a, b) => cost(a) / a.hunger_value - cost(b) / b.hunger_value || expiresFirst(a, b));
  for (const item of rations) {
    const servingCost = cost(item);
    const available = servingCost ? Math.floor(budget / servingCost) : Infinity;
    const servings = Math.min(item.count ?? 1, available);
    total += item.hunger_value * servings;
    budget -= servingCost * servings;
  }
  return total;
}

function meatTransmutation(observation, recipes) {
  const player = observation.player;
  if (player.prefab !== 'wilson' || player.busy || player.moving || observation.local_control?.encounter?.active
    || !(player.hunger?.current >= 60) || needsLight(observation) && !workspaceLit(observation)) return null;

  const meat = count(observation, 'meat');
  const morsels = count(observation, 'smallmeat');
  const carriedMeat = items(observation).filter(item => item.prefab === 'meat'
    && ['inventory', 'backpack'].includes(item.location));
  // The builder chooses the actual stack. Refresh only if every accessible
  // piece is near spoilage and the replica accounts for all of them.
  if (meat && (carriedMeat.reduce((sum, item) => sum + item.count, 0) !== meat
    || !carriedMeat.every(item => item.perish_percent > 0 && item.perish_percent <= 0.25))) return null;

  const up = recipes.transmute_meat;
  const down = recipes.transmute_smallmeat;
  const morselsNeeded = up?.ingredients?.find(item => item.prefab === 'smallmeat')?.amount;
  const meatNeeded = down?.ingredients?.find(item => item.prefab === 'meat')?.amount;
  if (!(morselsNeeded > 0) || up.product !== 'meat' || up.supported === false) return null;
  if (morsels >= morselsNeeded && up.can_build && canCarry(observation, 'meat', up.amount ?? 1)) {
    return issue('craft', { recipe: 'transmute_meat' }, 'Transmute carried morsels into fresh regular meat.');
  }
  if (down?.can_build && down.supported !== false && down.product === 'smallmeat'
    && meatNeeded > 0 && down.amount > 0 && morsels + Math.floor(meat / meatNeeded) * down.amount >= morselsNeeded
    && canCarry(observation, 'smallmeat', down.amount)) {
    return issue('craft', { recipe: 'transmute_smallmeat' }, 'Convert near-spoiling regular meat into morsels for fresh meat.');
  }
  return null;
}

function canCarry(observation, prefab, amount = 1, reserveSlot = false) {
  const inventory = observation.inventory;
  const free = inventory?.free_slots ?? (inventory?.full === true ? 0 : Infinity);
  if (reserveSlot ? free > 1 && inventory?.main_free_slots !== 1 : free > 0) return true;
  let space = 0;
  for (const item of items(observation)) {
    if (item.prefab === prefab && item.location !== 'equipped' && Number.isFinite(item.max_stack)) {
      space += Math.max(0, item.max_stack - item.count);
      if (space >= amount) return true;
    }
  }
  return false;
}

/** Light extent is supplied by the native rendered light, with its own margin.
 * A remembered source or a lit player alone says nothing about the worksite. */
export function stationaryLightAt(observation, point = observation.player) {
  if (!validPoint(point)) return null;
  return list(observation.lights).find(light => validPoint(light) && light.radius > 0
    && distance(point, light) <= light.radius && distance(point, light) >= (light.min_radius ?? 0)) ?? null;
}

function bulbLightAtPlayer(observation) {
  return observation.world?.shard === 'caves' && observation.player?.in_light !== false
    && list(observation.lights).some(light => ['flower_cave', 'flower_cave_double', 'flower_cave_triple'].includes(light.prefab)
      && validPoint(light) && light.radius > 0 && distance(observation.player, light) <= light.radius);
}

export function workspaceLit(observation, target = observation.player) {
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
  && item.can_eat === true && item.health_value !== 0 && item.item_id && item.location !== 'equipped')).find(Boolean);
const issue = (verb, args, reason, extra = {}) => ({ status: 'running', command: { verb, args }, reason, ...extra });
const blocked = (reason, extra = {}) => ({ status: 'blocked', reason, ...extra });
const waiting = reason => ({ status: 'waiting', reason });

// This is a clearance check of the proposed straight approach, not a global
// navigation proof: the native pathfinder may take a different route. Recheck
// live threats and damage while actions run.
function threatOnApproach(observation, destination, ignoredTarget, origin = observation.player, inTransit = false) {
  if (!validPoint(origin) || !validPoint(destination)) return null;
  const clockwork = surfaceClockworkOnApproach(observation, origin, destination);
  if (clockwork) return clockwork;
  const dx = destination.x - origin.x, dz = destination.z - origin.z;
  const lengthSquared = dx * dx + dz * dz;
  const threats = list(observation.threats);
  const fightingGroup = ignoredTarget != null && threats.some(threat =>
    !isIdleResidentPig(threat) && manageableMobs.has(threat.prefab) && String(threat.target_id) === String(ignoredTarget));
  return threats.find(threat => {
    if (isSurfaceClockwork(observation, threat)) return false;
    if (isIdleResidentPig(threat)) return false;
    // An idle Slurtle Mound has the hostile tag. It cannot pursue a picker.
    // Keep checking the live Slurtles and any explicit avoidance order.
    if (threat.prefab === 'slurtlehole' && threat.disposition === 'ignore' && !threat.targeting_player
      && !threat.attacking && observation.local_control?.passage && observation.world?.shard === 'caves') return false;
    if (passageMobs.has(threat.prefab) && validPoint(threat)) return !inTransit && distance(destination, threat) < 7;
    if (ignoredTarget != null && String(threat.target_id) === String(ignoredTarget)) return false;
    // Native combat handles the observed common-mob group and incoming attacks.
    // Do not recursively retarget because each opponent blocks another one.
    if (fightingGroup && manageableMobs.has(threat.prefab)) return false;
    if (!validPoint(threat)) return false;
    const originClearance = distance(origin, threat);
    const outward = dx * (origin.x - threat.x) + dz * (origin.z - threat.z) >= 0;
    const idleFrog = isIdleFrog(threat);
    if (idleFrog && outward && lengthSquared > 0) return false;
    // A creature entering the screening margin must not trap every direction:
    // this dot product makes distance nondecreasing along the entire segment.
    // Require a clear endpoint; the independent <=8-unit danger stop remains.
    if ((originClearance >= 8 || observation.world?.shard === 'caves' && isRuinsThreat(threat))
      && originClearance <= 10 && distance(destination, threat) >= 12
      && outward) return false;
    const along = lengthSquared === 0 ? 0 : Math.max(0, Math.min(1,
      ((threat.x - origin.x) * dx + (threat.z - origin.z) * dz) / lengthSquared));
    return Math.hypot(threat.x - origin.x - along * dx, threat.z - origin.z - along * dz) <= (idleFrog ? idleFrogClearance : 10);
  }) ?? null;
}

function nearbySupply(observation, navigation, failedTargets, destination, orders = {}, { pickup, caveScout } = {}) {
  const player = observation.player;
  if (!validPoint(player) || hungry(observation, 35) || destination?.avoid_webs) return null;
  const passing = destination?.native_route === true || caveScout && validPoint(destination);
  if (passing && (distance(player, destination) <= passingPickupRadius
    || !pickup && validPoint(orders.last_route_pickup) && distance(player, orders.last_route_pickup) < 2 * passingPickupRadius)) return null;
  const gathers = list(orders.pending_gathers).filter(goal => count(observation, goal.product) < goal.count);
  const wanted = new Set(gathers.map(goal => goal.product));
  const lowFood = passing && carriedFoodHunger(observation) < (orders.provision_hunger ?? foodReserveHunger);
  const portable = heldLight(observation);
  const needMeat = count(observation, 'meat') < 2;
  const dens = activeSurfaceSpiderDens(observation, navigation);
  const priority = target => {
    if (passing && wanted.has(target.product)) return -2;
    if (lowFood && forageFood(observation, target.product)) return -1;
    if (target.product === 'nightmarefuel' || needMeat && target.product === 'meat') return 0;
    if (target.action === 'PICKUP') return 1;
    if (target.product === 'livinglog') return 2;
    return target.action === 'PICK' ? 3 : 4;
  };
  const candidates = [];
  for (const raw of list(observation.targets)) {
    if (orders.mole_bait && String(raw.target_id) === orders.mole_bait.id) continue;
    const target = orderedSource(raw, orders.sources);
    if (!target || target.target_id == null || !validPoint(target) || target.approach?.reachable !== true
      || failedTargets.has(String(target.target_id))) continue;
    const order = gathers.findIndex(goal => goal.product === target.product);
    const row = gathers[order];
    const cost = row && shoppingCost(player, target, destination, row);
    if (row && !cost) continue;
    const held = count(observation, target.product);
    const eagerCarrot = target.product === 'carrot' && held < 35
      && belowStandingLimit(orders.standing_orders, 'carrot', held, target.count ?? 1);
    if (passing && (!pickupActions.has(target.action)
      || !cost && distance(player, target) > (eagerCarrot ? 12 : passingPickupRadius)
      || hazardAtLanding(observation, navigation, target))) continue;
    if (pickup && (target.prefab !== pickup.prefab || target.product !== pickup.product || target.action !== pickup.action
      || distance(target, pickup) > 0.5)) continue;
    const tree = landmarkProducts[target.prefab]?.includes('livinglog') && ['CHOP', 'DIG'].includes(target.action);
    const pigHead = target.prefab === 'pighead' && target.action === 'HAMMER';
    const cap = target.action === 'DIG' && mushroomProducts[target.prefab];
    let product = tree ? 'livinglog' : target.product;
    if (pigHead) {
      const nearMermHouse = list(observation.structures).some(s => s.prefab === 'mermhouse' && validPoint(s) && distance(s, target) <= 18);
      if (!hasUsableArmor(observation) && nearMermHouse) continue;
      product = ['pigskin', 'twigs'].find(drop => canCarry(observation, drop, 2, true)
        && (belowStandingLimit(orders.standing_orders, drop, count(observation, drop), 2)
          || wanted.has(drop)));
    }
    const heldNow = count(observation, product);
    // Preserve room for loose drops. On cave surveys, pass dense patches
    // once we have a replacement torch unless a gather needs more.
    if (target.action === 'PICK' && !wanted.has(product) && (product === 'twigs' || product === 'cutgrass')) {
      if (caveScout && heldNow >= 2) continue;
      if (orders.standing_orders?.[product] === 'unlimited' && heldNow >= (product === 'twigs' ? 32 : 36)) continue;
    }
    const food = lowFood && orders.standing_orders?.[product] == null && forageFood(observation, product);
    const wingDrop = target.action === 'PICKUP' && (product === 'butterflywings' || product === 'butter');
    const quantity = cap || pigHead ? 2 : target.count ?? 1;
    if (!product || !canCarry(observation, product, quantity, true)
      || (!wanted.has(product) && !food && !wingDrop && (tree || !belowStandingLimit(orders.standing_orders, product, heldNow, quantity)))) continue;
    if (tree || cap || pigHead) {
      const tool = target.required_tool ?? toolForAction[target.action];
      if (!items(observation).some(item => (item.prefab === tool || item.prefab === upgradedTool[tool])
        && item.item_id && item.percent !== 0)) continue;
      if (needsLight(observation) && !workspaceLit(observation, target)) continue;
    } else if (!pickupActions.has(target.action)) continue;
    const gap = distance(player, target);
    const eagerCarrotNow = product === 'carrot' && heldNow < 35
      && belowStandingLimit(orders.standing_orders, 'carrot', heldNow, quantity);
    if (!cost && gap > (eagerCarrotNow ? 16 : product === 'meat' ? 12 : opportunisticRadius)) continue;
    // Ground drops are cheap and rare trees are scarce. Collect other plants
    // at our feet or along the leg so dense patches cannot pull us sideways.
    // Carrots are high-value safe cave rations — scoop every safe on-screen carrot up to 35.
    if (!cost && !tree && !pigHead && !eagerCarrotNow && target.action !== 'PICKUP' && gap > 4
      && (!validPoint(destination) || gap + distance(target, destination) - distance(player, destination) > 2)) continue;
    if (!cost && eagerCarrotNow && gap > 6
      && validPoint(destination) && gap + distance(target, destination) - distance(player, destination) > 12) continue;
    if ((!needsLight(observation) || portable || workspaceLit(observation, target))
      && !spiderDenOnApproach(dens, player, target)
      && !threatOnApproach(observation, target) && !guardSiteOnApproach(navigation, player, target)
      && !mobileHazardOnApproach(navigation, player, target)) candidates.push({ ...target, product, cost, order });
  }
  return candidates.sort((a, b) => (b.cost?.score ?? 0) - (a.cost?.score ?? 0) || a.order - b.order
    || priority(a) - priority(b) || distance(a, player) - distance(b, player))[0];
}

function threatReason(threat) {
  if (threat.guard_site) return `The route enters a witnessed pigguard area near (${threat.x.toFixed(1)}, ${threat.z.toFixed(1)}); choose a route around it.`;
  return `The direct approach passes within 10 units of observed ${threat.prefab ?? 'hostile creature'} at (${threat.x.toFixed(1)}, ${threat.z.toFixed(1)}); choose another route or clear the threat.`;
}

export function immediateThreat(observation, memory) {
  const rl = useRlCombat(memory);
  return actionableThreats(observation).find(target => {
    if (target.attackable !== true || target.target_id == null || !validPoint(target) || !validPoint(observation.player)) return false;
    if (target.prefab === 'minotaur') return false;
    const override = memory?.mob_policy?.targets?.[String(target.target_id)] ?? memory?.mob_policy?.prefabs?.[target.prefab];
    if (override === 'ignore' || override === 'safe') return false;
    const allowed = rl ? canRlEngageThreat(observation, target) : manageableMobs.has(target.prefab);
    return allowed && (target.targeting_player === true || distance(target, observation.player) <= 6);
  });
}

function danger(observation, { retreat = false, hunt = false, combatTarget, caveScout = false, rlCombat = false } = {}) {
  const health = observation.player?.health;
  if (observation.lifecycle === 'ghost' || (Number.isFinite(health?.current) && health.current <= 0)) return 'The player must be alive.';
  if (retreat || observation.local_control?.passage) return null;
  const threat = actionableThreats(observation).find(entity => !isIdleFrog(entity) && !passageMobs.has(entity.prefab) && !manageableMobs.has(entity.prefab)
    && !(rlCombat && canRlEngageThreat(observation, entity))
    && !(caveScout && isRuinsThreat(entity)) && (combatTarget == null || String(entity.target_id) !== String(combatTarget))
    && !(hunt && meatPrey.has(entity.prefab))
    && Number.isFinite(entity.distance) && entity.distance <= 8);
  return threat ? `Nearby ${threat.prefab ?? 'hostile creature'} is within 8 units; take control before continuing.` : null;
}

export function safeRetreatRoute(observation, destination, requireClearEndpoint, route) {
  const origin = observation.player;
  if (!validPoint(origin) || !validPoint(destination)) return false;
  const dx = destination.x - origin.x, dz = destination.z - origin.z;
  const lengthSquared = dx * dx + dz * dz;
  const gap = route?.kind === 'gap';
  return actionableThreats(observation).every(threat => {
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
  return validPoint(observation.player) && actionableThreats(observation).some(threat =>
    validPoint(threat) && distance(threat, observation.player) < radius);
}

export function retreatExits(observation, memory = {}) {
  const origin = observation.player;
  if (!validPoint(origin)) return [];
  const candidates = list(observation.exploration_points).filter(destination => validPoint(destination)
    && destination.passable !== false && !crossesCollider(list(observation.obstacles), origin, destination)
    && distance(origin, destination) >= 5 && distance(origin, destination) <= 35
    && !list(memory.failed_moves).some(failed => distance(destination, failed) < 5)
    && !guardSiteOnApproach(memory.navigation, origin, destination));
  const outward = candidates.filter(destination => safeRetreatRoute(observation, destination, true));
  if (outward.length) return outward;
  const threats = actionableThreats(observation);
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
// Native passage owns reactions to current mobile creatures. Fixed sites,
// dangerous landings, territorial/surface hazards, hunger and equipment still
// constrain the strategic route so planSurvival and survivalInterrupt agree.
const strategicHazardMobs = new Set([
  'tallbird', 'merm', 'mermguard', 'tentacle', 'tentacle_pillar', 'tentacle_pillar_arm',
  'pigguard', 'werepig', 'killerbee', 'walrus', 'bunnyman',
]);

export function strategicView(observation) {
  if (!observation?.local_control?.passage) return observation;
  return {
    ...observation,
    threats: list(observation.threats).filter(t =>
      t.disposition === 'safe'
      || isSurfaceClockwork(observation, t)
      || avoidedMobs.has(t.prefab)
      || strategicHazardMobs.has(t.prefab)
      || t.werepig === true),
  };
}

export function survivalInterrupt(observation, { retreat = false, hunt = false, combatTarget, destination, retreatRoute, workspace,
  navigation, previousPosition, emergencyEscape = false, opportunisticLoot = false, failedTargets = [], orders, caveScout = false, walking = false, working = false, passSpiders = walking } = {}) {
  const nativeWalk = Boolean(walking && !retreat && observation.local_control?.passage);
  if (nativeWalk) observation = { ...observation, threats: [] };
  const dangerReason = danger(observation, { retreat, hunt, combatTarget, caveScout });
  if (dangerReason) return { reason: dangerReason, terminal: true, kind: 'danger' };
  // A native ground click can go around an inlet. Only its endpoint and
  // Wilson's actual surroundings are known until he walks the route.
  const approachFrom = destination?.native_route ? destination : observation.player;
  const landingHazard = !retreat && !combatTarget && destination?.native_route && hazardAtLanding(observation, navigation, destination);
  if (landingHazard) return { reason: 'The selected landing is occupied by a hazard. Choose another approach.',
    kind: isIdleFrog(landingHazard) ? 'detour' : 'route' };
  if (!retreat && !combatTarget && spiderDenOnApproach(activeSurfaceSpiderDens(observation, navigation), approachFrom, destination)) {
    return { reason: 'Take a route around the spider den while its spiders are out.', kind: 'route' };
  }
  if (caveScout && !retreat && combatTarget == null && list(observation.threats).some(t =>
    isRuinsThreat(t) && t.targeting_player === true && distance(observation.player, t) <= 16)) {
    return { reason: 'A ruins creature is pursuing Wilson; replan defense or an escape.', kind: 'route' };
  }
  if (destination && guardSiteOnApproach(navigation, approachFrom, destination)) {
    return { reason: 'A witnessed pigguard area obstructs this route; choose a route around it.', kind: 'route' };
  }
  if (nativeWalk && list(observation.mobs).some(m => (m.targeting_player || m.attacking) && m.distance <= 10)
    && (!needsLight(observation) || heldLight(observation) || workspaceLit(observation))) return null;
  const passers = nearbyPassageMobs(observation, passSpiders && !combatTarget);
  const torch = heldLight(observation);
  if (!passers.length && daylightStow(observation, torch)) {
    return { reason: `Stow the ${torch.prefab} while natural light covers Wilson.`, kind: 'stow_light' };
  }
  const stationary = !retreat && (workspace && workspaceLit(observation, workspace)
    || walking && hasPortableLight(observation) && bulbLightAtPlayer(observation));
  if (needsLight(observation) && (!torch && !stationary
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
  if (!retreat && !combatTarget && !observation.player?.spawn_protected && hungry(observation, 15) && mealToEat(observation)) {
    return { reason: 'Pause work to eat before hunger becomes critical.', kind: 'food' };
  }
  if (nativeWalk && cavePursuit(observation)) return null;
  const routeObservation = passSpiders ? withoutOrdinarySpiders(observation) : observation;
  let forward = destination?.native_route ? null : destination;
  let heading;
  if (!retreat && !combatTarget && destination?.native_route && validPoint(previousPosition)) {
    const p = observation.player;
    const travelled = distance(previousPosition, p);
    if (travelled >= 0.1 && travelled < 6) {
      const dx = (p.x - previousPosition.x) / travelled, dz = (p.z - previousPosition.z) / travelled;
      heading = { x: dx, z: dz };
      const ahead = Math.min(3, distance(p, destination));
      const next = { x: p.x + dx * ahead, z: p.z + dz * ahead };
      forward = { x: p.x + dx * 5, z: p.z + dz * 5 };
      const threat = threatOnApproach(routeObservation, next, undefined, p, true);
      if (threat || guardSiteOnApproach(navigation, p, next)
        || spiderDenOnApproach(activeSurfaceSpiderDens(observation, navigation), p, next)) {
        return { reason: 'A hazard is in Wilson’s actual walking direction. Choose another approach.',
          kind: isIdleFrog(threat) ? 'detour' : 'route' };
      }
    }
  }
  const obstruction = !retreat && !combatTarget && threatOnApproach(routeObservation, destination, undefined, approachFrom);
  if (obstruction) return { reason: 'An observed creature obstructs the current approach. Choose another approach.',
    kind: isIdleFrog(obstruction) ? 'detour' : 'route' };
  if (passers.length && !retreat && !combatTarget && (!walking || passers.some(m => crossesCommittedAttack(observation.player, forward, m))))
    return { reason: 'Keep moving past the pursuer and sidestep a committed attack on the route.', kind: 'passage',
      ...(heading ? { heading } : {}) };
  if (walking && !retreat && !combatTarget && !emergencyEscape && !destination?.avoid_webs && !observation.player?.spawn_protected
    && !passers.length && !immediateThreat(observation) && items(observation).some(spoilsSoon)) {
    const meal = mealToEat(observation);
    if (meal && spoilsSoon(meal)) return { reason: `Pause to eat the perishing ${meal.prefab} while the serving fits.`, kind: 'food' };
  }
  if ((opportunisticLoot && walking || working) && !retreat && !combatTarget && !hungry(observation, 35)
    && !list(observation.mobs).some(m => m.targeting_player || m.attacking)) {
    const prey = shortPrey(observation, orders);
    const lit = observation.world?.phase === 'day' || prey?.prefab === 'mole'
      && heldLight(observation)?.prefab === 'lantern' && observation.player.in_light;
    if (lit && prey && (canStrikeMole(observation, prey) || items(observation).some(item =>
      ['spear', 'axe', 'pickaxe', 'hambat', 'goldenaxe', 'goldenpickaxe'].includes(item.prefab) && item.percent !== 0))) {
      return { reason: 'A short prey hunt is available on this leg.', kind: 'short_hunt' };
    }
  }
  if (opportunisticLoot && !passers.length && !retreat && !combatTarget && !emergencyEscape && !immediateThreat(observation)) {
    const loot = nearbySupply(observation, navigation, new Set(failedTargets), destination, orders, { caveScout });
    if (loot) return { reason: `Stop walking to collect nearby ${loot.product}.`, kind: 'loot', action: loot.action,
      ...(destination?.native_route || caveScout ? { pickup: { prefab: loot.prefab, product: loot.product, action: loot.action, x: loot.x, z: loot.z } } : {}) };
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

export function createSurvivalMemory(observation, goal, navigation, orders) {
  return {
    start_day: observation.world?.day, navigation, ...collectionOrders(orders),
    ...(orders?.combat_backend ? { combat_backend: orders.combat_backend } : {}),
    pending_gathers: goal?.type === 'gather' ? [goal] : [],
    visited: validPoint(observation.player) ? [{ x: observation.player.x, z: observation.player.z }] : [],
    failed_targets: [], failed_moves: [], failures: {},
    structures: structuresIn(observation), exploration_steps: 0,
    ...(goal?.type === 'forage_near_stairs' ? { forage_stairs: witnessedStairs(observation, navigation) } : {}),
    ...(goal?.type === 'provision' ? { provision_hunger: goal.hunger } : {}),
    ...(goal?.type === 'travel' ? { travel: createTravelMemory(observation, goal) } : {}),
    ...(goal?.type === 'labyrinth' ? { lane_landings: [] } : {}),
  };
}

function failureKey(action) {
  return `${action.verb}:${action.args?.recipe ?? action.args?.item_id ?? action.args?.target_id
    ?? (validPoint(action.args) ? `${action.args.x},${action.args.z}` : '')}`;
}

// Native light recovery can start between an evade and dispatch. The client
// rejects this move before testing the waypoint or issuing a walk.
const moveAwaitingLight = action => action.verb === 'move_to' && action.result == null
  && action.error.endsWith('Emergency light restoration is still in progress');

export function isRetryableActionFailure(action) {
  if (action.status !== 'failed' || typeof action.error !== 'string') return false;
  return Boolean(action.result?.temporary_obstruction) || moveAwaitingLight(action)
    || action.error.endsWith('Player is busy; wait for the current animation')
    || (action.verb === 'work' && action.error.endsWith('Work tool broke or was unequipped; controls released'));
}

export function reserveMoleBait(memory, bait) {
  memory.mole_bait = bait;
  memory.bait_attempt = bait.mole;
  memory.short_hunts = list(memory.short_hunts).filter(id => id !== bait.mole);
}

/** Store only witnessed outcomes, never infer inventory or structures from a
 * submitted command. The caller replaces its memory with this returned value. */
export function recordSurvivalResult(memory, action, observation) {
  const retryableFailure = isRetryableActionFailure(action);
  const next = {
    ...memory,
    visited: [...list(memory.visited)], failed_targets: [...list(memory.failed_targets)],
    failed_moves: [...list(memory.failed_moves)], failures: { ...memory.failures },
    structures: [...list(memory.structures)], exploration_steps: memory.exploration_steps ?? 0,
    placed_lights: list(memory.placed_lights).filter(torch =>
      !items(observation).some(item => String(item.item_id) === torch.target_id)),
    ...(memory.dropped_gear ? {
      dropped_gear: list(memory.dropped_gear).filter(gear =>
        !items(observation).some(item => String(item.item_id) === String(gear.target_id))
        && !(action.status === 'succeeded' && action.verb === 'harvest' && String(action.args?.target_id) === String(gear.target_id))),
    } : {}),
    ...(memory.travel ? { travel: { ...memory.travel, waypoints: memory.travel.waypoints.map(point => ({ ...point })) } } : {}),
  };
  if (action.status === 'succeeded' && (action.verb === 'toss_torch' || action.verb === 'drop_light' && action.result?.prefab === 'lantern')
    && action.result?.lit === true && action.result.target_id != null && validPoint(action.result)) {
    const torch = { target_id: String(action.result.target_id), ...(action.result.prefab ? { prefab: action.result.prefab } : {}),
      x: action.result.x, z: action.result.z };
    next.placed_lights = [...next.placed_lights.filter(existing => existing.target_id !== torch.target_id), torch].slice(-4);
  }
  if (action.status === 'succeeded' && action.verb === 'work' && action.args?.pack_station
    && action.result?.packed_station && action.result.product === 'researchlab' && validPoint(action.result)) {
    const position = observation.player;
    const lookout = validPoint(position) && distance(position, action.result) <= 8 ? position : action.result;
    next.station_salvage = { x: action.result.x, z: action.result.z, lookout: { x: lookout.x, z: lookout.z },
      anchor: memory.navigation?.nodes.find(node => node.id === memory.navigation.last && distance(node, lookout) <= 6)?.id,
      drops: list(action.result.drops).map(drop => ({ target_id: String(drop.target_id), prefab: drop.prefab })) };
    next.structures = next.structures.filter(station => String(station.target_id) !== String(action.result.target_id));
  }
  if (action.status === 'succeeded' && action.verb === 'work' && action.result?.action === 'DIG') {
    next.dug_living_logs = list(action.result.drops).filter(drop => drop.prefab === 'livinglog').map(drop => String(drop.target_id));
  }
  if (action.status === 'succeeded' && action.verb === 'work' && action.result?.action === 'HAMMER'
    && !action.result.packed_station) {
    const dropIds = list(action.result.drops)
      .filter(drop => drop.target_id != null && ['pigskin', 'boards', 'cutstone', 'twigs'].includes(drop.prefab))
      .map(drop => String(drop.target_id));
    if (dropIds.length) next.hammer_drops = [...new Set([...list(memory.hammer_drops), ...dropIds])].slice(-24);
  }
  if (action.status === 'succeeded' && action.verb === 'harvest' && action.result?.gained > 0 && memory.hammer_drops) {
    next.hammer_drops = memory.hammer_drops.filter(id => id !== String(action.args?.target_id));
  }
  if (action.status === 'succeeded' && action.verb === 'harvest' && next.dug_living_logs) {
    next.dug_living_logs = next.dug_living_logs.filter(id => id !== String(action.args?.target_id));
  }
  const salvage = memory.station_salvage;
  if (salvage && action.status === 'succeeded' && action.verb === 'harvest' && action.result?.gained > 0
    && validPoint(observation.player) && distance(observation.player, salvage) <= 12) {
    let gained = action.result.gained;
    // Nearby drops can merge. Account only for an observed inventory increase
    // of the expected product, preferring the native ID if it still exists.
    const remaining = [...salvage.drops].sort((a, b) =>
      Number(b.target_id === String(action.args?.target_id)) - Number(a.target_id === String(action.args?.target_id)))
      .filter(drop => {
        if (drop.prefab !== action.result.product || gained <= 0) return true;
        gained -= 1;
        return false;
      });
    next.station_salvage = { ...salvage, drops: remaining };
  }
  if (salvage && (observation.recipes?.researchlab?.buffered
    || (action.status === 'succeeded' && action.verb === 'craft' && action.result?.built === true && action.result.product === 'researchlab'))) {
    next.station_salvage = null;
  }
  if (action.verb === 'move_to' && action.butterfly_approach && !retryableFailure) {
    next.butterfly_approaches = [...list(memory.butterfly_approaches), action.butterfly_approach].slice(-32);
  }
  if (action.verb === 'attack' && action.opportunistic_hunt && !retryableFailure) {
    next.short_hunts = [...list(memory.short_hunts), String(action.args.target_id)].slice(-32);
    if (action.status === 'succeeded' && action.result?.killed && memory.mole_bait?.mole === String(action.args.target_id))
      next.mole_bait = { ...memory.mole_bait, killed: true };
    const prey = action.result?.prefab ?? list(observation.targets).find(t => String(t.target_id) === action.args.target_id)?.prefab;
    if (prey === 'butterfly') next.butterfly_hunts = (memory.butterfly_hunts ?? 0) + 1;
  }
  if (action.verb === 'drop_item' && action.bait_for) {
    next.bait_attempt = action.bait_for;
    if (action.status === 'succeeded' && action.result?.dropped && action.result.target_id) {
      reserveMoleBait(next, {
        id: String(action.result.target_id), mole: action.bait_for,
        x: action.result.x, z: action.result.z, at: action.finished_at,
      });
    }
  }
  if (action.verb === 'harvest' && String(action.args?.target_id) === memory.mole_bait?.id && action.status === 'succeeded')
    next.mole_bait = null;
  if (action.verb === 'eat') {
    if (action.lichen_meal && action.status === 'succeeded' && action.result?.product === 'cutlichen') {
      next.lichen_meal = count(observation, 'cutlichen') > 0 && (action.result.hunger_after ?? 150) < 140;
    } else if (!retryableFailure) {
      next.lichen_meal = false;
    }
  }
  if (action.status === 'succeeded' && action.verb === 'craft' && action.result?.built === true
    && prototypers[action.result.product] && action.result.target_id != null && Number.isFinite(action.finished_at)) {
    next.prototyper_startup = { target_id: String(action.result.target_id), finished_at: action.finished_at };
  }
  if (action.status === 'succeeded' && action.verb === 'craft' && action.result?.built === true
    && action.result.product === 'campfire' && action.result.target_id != null && needsLight(observation) && !healthyLight(observation)) {
    next.emergency_campfire = { target_id: String(action.result.target_id), day: observation.world?.day,
      finished_at: action.finished_at };
  }
  if (next.lane_landings && !retryableFailure && validPoint(observation.player)
    && (action.verb === 'move_to' || action.verb === 'follow_cave_edge')) {
    const { x, z } = observation.player;
    next.lane_landings = [...next.lane_landings, { x, z }].slice(-10);
  }
  if (next.travel && action.verb === 'move_to') {
    const route = next.travel;
    const index = Math.min(route.cursor, route.waypoints.length - 1);
    const waypoint = route.waypoints[index];
    if (validPoint(waypoint) && validPoint(action.args) && distance(waypoint, action.args) < 0.000001) {
      if (action.status === 'failed' && !retryableFailure) route.error = `Waypoint ${index + 1} failed; inspect the route before starting another travel task.`;
      if (action.status === 'succeeded') {
        const arrival = action.waypointObservation ?? observation.player;
        if (!validPoint(arrival) || distance(arrival, waypoint) > 1) {
          route.error = `Waypoint ${index + 1} has no observed arrival despite a completed move; inspect the player position.`;
        } else {
          route.cursor = Math.max(route.cursor, index + 1);
          // Consecutive duplicate/near-identical waypoints can share one actual
          // arrival. Unrelated moves, food collection, and visited points cannot.
          while (route.cursor < route.waypoints.length
            && distance(arrival, route.waypoints[route.cursor]) <= 1) route.cursor += 1;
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
  // Retain the two-attempt budget for the same destination even when a
  // light refusal leaves its route eligible for replanning.
  if (action.status === 'failed' && (!retryableFailure || moveAwaitingLight(action))) {
    next.failures[failureKey(action)] = (next.failures[failureKey(action)] ?? 0) + 1;
  }
  if (action.status === 'failed' && !retryableFailure) {
    if (action.verb === 'move_to' && validPoint(action.args)) {
      const failure = { x: action.args.x, z: action.args.z };
      if (observation.world?.shard === 'caves' && observation.terrain?.overhang && validPoint(observation.player)
        && action.error?.includes('Movement stalled without')) failure.rim = { x: observation.player.x, z: observation.player.z };
      if (/Walking route (?:reaches|entered) visible webbed ground/.test(action.error ?? '') && validPoint(observation.player)) {
        failure.web = true;
        failure.from = { x: observation.player.x, z: observation.player.z };
      }
      next.failed_moves.push(failure);
    }
    if (action.verb !== 'attack' && action.args?.target_id) next.failed_targets.push(String(action.args.target_id));
  } else if (action.status === 'succeeded') {
    delete next.failures[failureKey(action)];
    if (action.verb === 'move_to' && validPoint(observation.player)) {
      const actual = { x: observation.player.x, z: observation.player.z };
      if (action.work_landmark) next.work_lookouts = [...list(memory.work_lookouts), { site: action.work_landmark, ...actual }].slice(-32);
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
  const fresh = list(observation.structures).filter(validPoint);
  return [...fresh, ...list(memory.navigation?.structures ?? memory.structures).filter(station =>
    !fresh.some(seen => station.prefab === seen.prefab && distance(station, seen) < 1))];
}

/** Pure one-step planner. Re-run only after the current native action completes.
 * Counts in gather/craft goals are desired inventory totals, not dispatch counts. */
export function planSurvival(observation, goal, memory = {}) {
  const passSpiders = passesOrdinarySpiders(goal, memory);
  if (goal?.type !== 'retreat') observation = strategicView(observation);
  const routeObservation = passSpiders ? withoutOrdinarySpiders(observation) : observation;
  const step = planSurvivalStep(routeObservation, goal, memory);
  const next = recoverPlacedLight(routeObservation, goal, memory, resumeInterruptedWalk(observation, goal, memory, step));
  const plan = observation?.local_control?.passage ? next : passPursuers(observation, goal, memory, next, passSpiders);
  if (goal?.type !== 'travel') return plan;
  const route = memory.travel ?? createTravelMemory(observation ?? {}, goal);
  let cursor = route.cursor;
  const last = route.waypoints.at(-1);
  if (cursor === route.waypoints.length && validPoint(last) && validPoint(observation?.player)
    && distance(last, observation.player) > 1) cursor -= 1;
  return { ...plan, waypoint_index: cursor < route.waypoints.length ? cursor + 1 : null,
    remaining: route.waypoints.length - cursor, waypoint_count: route.waypoints.length };
}

// The native stop and the next action are separate exchanges. Confirm both the
// optional pickup and the saved destination against what Wilson can see now.
function resumeInterruptedWalk(observation, goal, memory, step) {
  const leg = memory.interrupted_walk;
  if (!leg || step.route_pickup || step.status !== 'running' || step.emergency_escape || step.combat_target || step.returning_to_stairs
    || goal.type === 'retreat' || !['move_to', 'harvest', 'work', 'open_tumbleweed'].includes(step.command?.verb)
    || step.safety && (step.safety !== 'food' || hungry(observation, 35))) return step;
  const destination = leg.plan.command.args;
  if (distance(observation.player, destination) > 64 || list(memory.failed_moves).some(f => distance(f, destination) < 5)
    || survivalInterrupt(observation, { destination, walking: true, navigation: memory.navigation,
      caveScout: isCaveScout(goal), hunt: goal.type === 'hunt' })) return step;
  if (leg.pickup && !nearbyPassageMobs(observation, true).length && !immediateThreat(observation)) {
    const target = nearbySupply(observation, memory.navigation, new Set(memory.failed_targets), destination, memory,
      { pickup: leg.pickup, caveScout: isCaveScout(goal) });
    if (target) return issue('harvest', { target_id: String(target.target_id) }, `Collect passing ${target.product} before continuing.`,
      { route_pickup: true, ...(needsLight(observation) && !heldLight(observation) ? { workspace: { x: target.x, z: target.z } } : {}) });
  }
  return { ...leg.plan, resuming_walk: true };
}

function nearbyPassageMobs(observation, passSpiders) {
  return validPoint(observation?.player) ? list(observation.threats).filter(t => (passageMobs.has(t.prefab)
    || passSpiders && t.prefab === 'spider' && (t.targeting_player || t.attacking)) && validPoint(t)
    && distance(observation.player, t) <= 8) : [];
}

function crossesCommittedAttack(origin, dest, mob) {
  if (!['merm', 'spider'].includes(mob.prefab) || !mob.attacking || !validPoint(dest) || distance(origin, mob) > 5) return false;
  const dx = dest.x - origin.x, dz = dest.z - origin.z, length = Math.hypot(dx, dz);
  if (!length) return true;
  const ahead = ((mob.x - origin.x) * dx + (mob.z - origin.z) * dz) / length;
  const side = Math.abs((mob.x - origin.x) * dz - (mob.z - origin.z) * dx) / length;
  return ahead > 0 && ahead <= length + 1 && side < Math.min(2.2, distance(origin, mob) * 0.6);
}

function passPursuers(observation, goal, memory, plan, passSpiders) {
  const passers = nearbyPassageMobs(observation, passSpiders);
  const passingSpiderWithLight = passers.some(m => m.prefab === 'spider') && heldLight(observation);
  if (!passers.length || observation.lifecycle !== 'in_game' || observation.player.busy || observation.player.controls_enabled === false
    || observation.player.health?.current <= 0 || observation.inventory?.active_item || plan.emergency_escape || plan.combat_target
    || goal?.type === 'retreat' || plan.status === 'succeeded'
    || plan.safety === 'light' && needsLight(observation) && !passingSpiderWithLight || plan.safety === 'food' && hungry(observation, 15)) return plan;
  const origin = observation.player;
  if (danger(observation) || (needsLight(observation) && !heldLight(observation))) return plan;
  const walk = plan.command?.verb === 'move_to' ? plan.command.args : null;
  const goalPoint = goal?.type === 'travel' ? goal.waypoints?.[memory.travel?.cursor ?? 0] : null;
  const work = list(observation.targets).find(t => String(t.target_id) === plan.command?.args?.target_id)
    ?? list(observation.targets).find(t => goal?.type === 'gather' && t.product === goal.product && validPoint(t));
  const dest = plan.resuming_walk ? walk : goalPoint ?? memory.passage_destination ?? work ?? walk;
  const clearance = point => Math.min(...passers.map(m => distance(point, m)));
  const swing = point => passers.find(m => crossesCommittedAttack(origin, point, m));
  const heading = plan.resuming_walk && memory.interrupted_walk?.heading;
  const ahead = heading ? { x: origin.x + 5 * heading.x, z: origin.z + 5 * heading.z } : null;
  const toward = ahead ?? dest;
  const progress = p => validPoint(toward) ? (p.x - origin.x) * (toward.x - origin.x) + (p.z - origin.z) * (toward.z - origin.z) : 0;
  const strike = swing(walk?.native_route ? ahead : walk ?? dest);
  if (walk && (walk.native_route || !validPoint(dest) || progress(walk) > 0)
    && passers.every(m => m.prefab === 'spider' || m.prefab === 'worm' || distance(walk, m) >= 7) && !strike) return plan;
  const routeObservation = passSpiders ? withoutOrdinarySpiders(observation) : observation;
  const route = list(observation.exploration_points).filter(p => validPoint(p) && p.passable !== false && !p.web && distance(origin, p) >= 5
    && (!validPoint(dest) || distance(dest, origin) < 1 || progress(p) >= 0) && !swing(p)
    && clearance(p) >= 7 && !threatOnApproach(routeObservation, p) && !guardSiteOnApproach(memory.navigation, origin, p)
    && !list(memory.failed_moves).some(f => distance(f, p) < 2)
    && !mobileHazardOnApproach(memory.navigation, origin, p) && !crossesCollider(list(observation.obstacles), origin, p))
    .sort((a,b) => progress(b) - progress(a) || clearance(b) - clearance(a))[0];
  return route ? issue('move_to', {x: route.x, z: route.z}, strike
    ? `The ${strike.prefab} has committed to an attack. Pass its flank and continue toward the destination.`
    : 'Keep moving toward the objective and clear the pursuers before stopping.', {safety: 'passage', passage_destination: dest})
    : waiting('Keep local defense active until the pursuers clear or a safe passage opens.');
}

function recoverPlacedLight(observation, goal, memory, plan) {
  if (!observation?.player || observation.player.busy || (plan.status === 'blocked' && !plan.needs_portable_light) || goal?.type === 'retreat'
    || plan.combat_target != null || plan.safety === 'stow_light' || (plan.safety === 'food' && hungry(observation, 10))) return plan;
  const daylight = surfaceDaylight(observation);
  const destination = plan.command?.verb === 'move_to' ? plan.command.args
    : plan.command?.verb === 'harvest' ? list(observation.targets).find(target =>
      String(target.target_id) === String(plan.command.args.target_id)) : null;
  const placedEntries = list(memory.placed_lights);
  const owned = new Set(placedEntries.map(torch => String(torch.target_id)));
  const lanternOwned = new Set(placedEntries.filter(entry => entry.prefab === 'lantern').map(entry => String(entry.target_id)));
  const carriedIds = new Set(items(observation).map(item => String(item.item_id)));
  const target = list(observation.targets).filter(target => portablePrefab(target.prefab) && target.action === 'PICKUP'
    && (reachableTarget(target) || (target.prefab === 'lantern' && validPoint(target.route_landing)))
    && owned.has(String(target.target_id)) && validPoint(target) && validPoint(observation.player)
    && distance(target, observation.player) <= (target.prefab === 'lantern' ? 35 : opportunisticRadius)
    && !carriedIds.has(String(target.target_id)))
    .sort((a, b) => Number(b.prefab === 'lantern') - Number(a.prefab === 'lantern')
      || distance(a, observation.player) - distance(b, observation.player))
    .find(target => {
      const isLantern = target.prefab === 'lantern';
      if (!isLantern && plan.safety === 'food' && hungry(observation, 35)) return false;
      if (!daylight && plan.status !== 'succeeded' && !plan.needs_portable_light && !validPoint(destination)) {
        return isLantern && distance(target, observation.player) > opportunisticRadius;
      }
      if (daylight || plan.status === 'succeeded' || plan.needs_portable_light) return true;
      const light = list(observation.lights).find(light => String(light.target_id) === String(target.target_id));
      return !light || !validPoint(light) || !(light.radius > 0)
        || distance(destination, light) > Math.min(light.radius, opportunisticRadius);
    });
  if (!target) {
    // If combat kiting moved Wilson just outside immediate target vision of a
    // tracked dropped lantern (35-64u), walk back to reacquire and recover it
    // before leaving the area.
    const remoteLantern = placedEntries.find(entry => (entry.prefab === 'lantern' || lanternOwned.has(String(entry.target_id)))
      && !carriedIds.has(String(entry.target_id)) && !list(memory.failed_targets).includes(String(entry.target_id))
      && validPoint(entry) && validPoint(observation.player)
      && distance(entry, observation.player) > 3 && distance(entry, observation.player) <= 64
      && !list(memory.failed_moves).some(f => distance(f, entry) < 5)
      && !(threatOnApproach(observation, entry) ?? guardSiteOnApproach(memory.navigation, observation.player, entry)));
    if (remoteLantern && canCarry(observation, 'lantern') && (!needsLight(observation) || heldLight(observation) || travelLight(observation))) {
      if (needsLight(observation) && !heldLight(observation)) {
        const spare = travelLight(observation);
        if (spare) return issue('equip', { item_id: String(spare.item_id) },
          'Equip carried light to return and recover the dropped lantern.', { recovering_light: String(remoteLantern.target_id), safety: 'light' });
      }
      return issue('move_to', { x: remoteLantern.x, z: remoteLantern.z, native_route: true },
        'Return to the tracked dropped lantern before leaving the combat area.', { recovering_light: String(remoteLantern.target_id) });
    }
    return plan;
  }
  const targetId = String(target.target_id);
  const extra = { recovering_light: targetId };
  if (list(memory.failed_targets).includes(targetId)) {
    return blocked('The placed light could not be recovered; inspect its pickup and inventory space before continuing.', extra);
  }
  const threat = threatOnApproach(observation, target) ?? guardSiteOnApproach(memory.navigation, observation.player, target);
  if (threat) return blocked(`Cannot safely recover the placed torch. ${threatReason(threat)}`, extra);
  if (!canCarry(observation, target.prefab)) return blocked('Inventory is full; make room to recover the nearby placed light.', extra);
  if (needsLight(observation)) {
    const held = heldLight(observation);
    if (!held) {
      const spare = travelLight(observation);
      if (!spare) {
        if (!workspaceLit(observation, target)) return plan;
        return issue('harvest', { target_id: targetId },
          `Recover the worksite ${target.prefab} and equip it before leaving its light.`,
          { ...extra, safety: 'light', workspace: { x: target.x, z: target.z } });
      }
      return issue('equip', { item_id: String(spare.item_id) },
        'Equip the spare torch before recovering the placed light, so pickup cannot leave darkness.', { ...extra, safety: 'light' });
    }
  }
  if (!reachableTarget(target) && validPoint(target.route_landing) && distance(observation.player, target.route_landing) > 1) {
    return issue('move_to', { x: target.route_landing.x, z: target.route_landing.z, native_route: true },
      `Approach the dropped ${target.prefab} along passable ground before recovering it.`, extra);
  }
  return issue('harvest', { target_id: targetId },
    `Recover the nearby ${target.prefab} placed by this task before leaving the finished workspace.`, extra);
}

function planSurvivalStep(observation, goal, memory = {}) {
  if (!observation || observation.observation_failed) return blocked('A valid client observation is required.');
  if (observation.lifecycle !== 'in_game' || !observation.player) return blocked('The player must be alive and in the game.');
  if (observation.player.controls_enabled === false) return blocked('Player controls are unavailable; close blocking menus.');
  if (observation.inventory?.active_item) return blocked('Put away the active cursor item before autonomous play.');
  if (goal?.type === 'labyrinth' && observation.world?.shard !== 'caves') return blocked('Start the Labyrinth task in the caves.');
  if (goal?.type === 'labyrinth' && guardianOnApproach(observation)) {
    const ag = guardianContact(observation);
    if (goal.on_guardian === 'handoff' || memory.guardian_handoff === true) {
      return {
        status: 'succeeded',
        guardian_sighted: ag,
        handoff_ready: true,
        reason: 'Living Guardian sighted on the connected approach; ready for paired checkpoint and AG RL handoff.',
      };
    }
    return {
      ...blocked('Living Guardian on the connected approach. Stop for the paired save.'),
      guardian_sighted: ag,
      handoff_ready: true,
    };
  }
  const head = observation.inventory?.equipped?.head;
  if (observation.world?.shard === 'caves' && !observation.player.busy
    && ['slurper', 'bat_boss', 'bat_boss_shadow'].includes(head?.prefab) && head.item_id) {
    return { status: 'running', command: { verb: 'unequip', args: { item_id: String(head.item_id) } }, reason: 'Knock the attached creature off Wilson’s head.' };
  }
  if (observation.world?.shard === 'caves' && observation.player.in_light && !observation.player.busy && !head) {
    const helmet = items(observation).find(item => item.prefab === 'footballhat' && item.percent !== 0 && item.item_id);
    if (helmet) return { status: 'running', command: { verb: 'equip', args: { item_id: String(helmet.item_id) } }, reason: 'Put the carried football helmet back on before continuing through the caves.' };
  }
  const passiveFood = goal?.type === 'recover' ? recoveryFood(observation) : null;
  const rlCombat = useRlCombat(memory);
  const avoided = actionableThreats(observation).find(threat => !isIdleFrog(threat) && validPoint(threat) && (
    (avoidedMobs.has(threat.prefab) && (threat.targeting_player === true || (validPoint(observation.player) && distance(threat, observation.player) <= 8)))
    || (rlCombat && isSurfaceClockwork(observation, threat)
      && (threat.targeting_player === true || (validPoint(observation.player) && distance(threat, observation.player) <= 14)))
    || (rlCombat && goal?.type !== 'hunt' && !(isCaveScout(goal) && isRuinsThreat(threat))
      && !passageMobs.has(threat.prefab) && !hasUsableArmor(observation)
      && (unarmoredAvoidMobs.has(threat.prefab) || threat.werepig === true)
      && (threat.targeting_player === true || (validPoint(observation.player) && distance(threat, observation.player) <= 8)))
  ));
  if (!observation.local_control?.passage && goal?.type !== 'retreat' && avoided) {
    return { ...planSurvivalStep(observation, { type: 'retreat' }, memory), emergency_escape: true };
  }
  const dangerReason = danger(observation, { retreat: goal?.type === 'retreat', hunt: goal?.type === 'hunt', caveScout: isCaveScout(goal) && observation.world?.shard === 'caves', rlCombat });
  if (dangerReason) return blocked(dangerReason);
  if (observation.player.busy) return waiting('Waiting for the native action animation to finish.');
  if (!goal || !['gather', 'provision', 'craft', 'science_and_backpack', 'survive', 'travel', 'labyrinth', 'explore', 'find_poi', 'scout', 'retreat', 'recover', 'hunt', 'forage_near_stairs', 'prepare_cave_entry'].includes(goal.type)) return blocked('Unknown survival goal.');
  const caveScout = isCaveScout(goal);
  if (caveScout) {
    if (observation.world?.shard !== 'caves') return blocked('Start this search in the caves.');
    const sighting = caveScoutSighting(observation, goal);
    if (sighting) return sighting;
  }

  const roamingDens = activeSurfaceSpiderDens(observation, memory.navigation);
  const routeThreat = (destination, ignoredTarget, origin = observation.player) => {
    if (destination?.native_route || destination?.approach?.reachable === false && validPoint(destination.route_landing)) {
      const hazard = hazardAtLanding(observation, memory.navigation, destination, roamingDens);
      if (hazard) return hazard;
      origin = destination;
    }
    return (ignoredTarget == null ? spiderDenOnApproach(roamingDens, origin, destination) : null)
      ?? threatOnApproach(observation, destination, ignoredTarget, origin)
      ?? guardSiteOnApproach(memory.navigation, origin, destination)
      ?? (goal.type !== 'retreat' ? recentMermHitOnApproach(memory.navigation, origin, destination) : null);
  };
  const failedLanding = p => list(memory.failed_moves).some(f => {
    if (distance(f, p) < (f.web ? 14 : 5)) return true;
    if (f.web && f.from && distance(observation.player, f.from) <= 24) {
      const fd = distance(f, f.from), pd = distance(p, f.from);
      if (fd >= 2 && pd >= 2) {
        const dot = ((p.x - f.from.x) * (f.x - f.from.x) + (p.z - f.from.z) * (f.z - f.from.z)) / (fd * pd);
        if (dot > 0.65) return true;
      }
    }
    if (!caveScout || !f.rim || distance(observation.player, f.rim) > 18) return false;
    // Nearby clicks on the far bank can all lead back to the same stuck lip.
    const forward = (p.x - f.rim.x) * (f.x - f.rim.x) + (p.z - f.rim.z) * (f.z - f.rim.z);
    return forward > 0.5 * distance(f, f.rim) * distance(p, f.rim);
  });
  const canRouteTo = p => validPoint(p) && distance(observation.player, p) <= 64
    && !failedLanding(p) && !routeThreat({ ...p, native_route: true });
  const recipes = observation.recipes ?? {};
  const failedTargets = new Set(list(memory.failed_targets).map(String));
  const observedTargets = list(observation.targets).filter(t => String(t.target_id) !== memory.mole_bait?.id).map(target => orderedSource(target, memory.sources))
    .filter(target => target && (reachableTarget(target) || (pickupActions.has(target.action) || workActions.has(target.action) || target.action === 'OPEN')
      && canRouteTo(target.route_landing)) && !failedTargets.has(String(target.target_id)))
    .sort((a, b) => Number(reachableTarget(b)) - Number(reachableTarget(a)) || (a.distance ?? Infinity) - (b.distance ?? Infinity));
  const targets = observedTargets.filter(target => !routeThreat(target));
  if (goal.type === 'gather' && memory.shopping_waypoint) {
    const score = target => shoppingCost(observation.player, target, memory.shopping_waypoint, goal)?.score ?? 0;
    targets.sort((a, b) => score(b) - score(a));
  }
  const isolatedCharcoalTree = () => targets.find(t => t.ignitable === true && t.action === 'CHOP' && !t.burnt);
  const burningCharcoalSites = () => {
    const visible = list(observation.targets).filter(t => t.burning === true);
    const remote = list(memory.navigation?.resources).filter(t => t.charcoal_lookout != null && t.action === 'OBSERVE'
      && !list(observation.targets).some(seen => validPoint(seen) && distance(t, seen) < 0.5));
    return [...visible, ...remote];
  };
  const structures = knownStructures(observation, memory);
  // Multiple goals for the same recipe specify successive inventory totals.
  const craftTotals = new Map();
  for (const pending of list(memory.pending_crafts)) {
    const name = recipeName(pending.recipe);
    craftTotals.set(name, Math.max(craftTotals.get(name) ?? 0, pending.count ?? 1));
  }
  const engineTrip = memory.autumn_progression && craftTotals.has('researchlab2') && !recipes.researchlab2?.buffered
    && !structures.some(s => s.prefab === 'researchlab2');
  const gathered = engineTrip && memory.sources?.pighouse ? new Set(['boards']) : undefined;
  const holdingLight = heldLight(observation);
  const atNight = needsLight(observation);
  const cavePursuers = caveScout ? actionableThreats(observation).filter(t => isRuinsThreat(t)
    && t.targeting_player === true && validPoint(t) && distance(observation.player, t) <= 16)
    .sort((a,b) => distance(observation.player, a) - distance(observation.player, b)) : [];
  const pursuer = cavePursuers[0];
  const soloDefense = pursuer && provenSoloDefense.has(pursuer.prefab) && pursuer.attackable === true
    && actionableThreats(observation).filter(t => validPoint(t) && distance(observation.player, t) <= 16).length === 1
    && workspaceLit(observation, pursuer) && observation.player.health?.current >= 60
    && equipped(observation).some(i => ['armorwood','footballhat'].includes(i.prefab) && i.percent > .35)
    && items(observation).some(i => ['axe','goldenaxe','spear','hambat'].includes(i.prefab) && i.percent !== 0);
  const opponent = (soloDefense ? pursuer : null) ?? immediateThreat(observation, memory)
    ?? (goal.type === 'hunt' ? actionableThreats(observation).find(target => meatPrey.has(target.prefab)
      && target.targeting_player === true && target.attackable === true && validPoint(target)) : null);
  const ingredients = name => list(recipes[recipeName(name)]?.ingredients)
    .filter(ingredient => typeof ingredient.prefab === 'string' && Number.isFinite(ingredient.amount) && ingredient.amount > 0);
  const lightCount = portableLights(observation).reduce((total, item) => total + (item.count ?? 1), 0);
  const canCraftTorch = recipes.torch?.can_build && recipes.torch.supported !== false && ingredients('torch').length > 0
    && ingredients('torch').every(ingredient => count(observation, ingredient.prefab) >= ingredient.amount);
  const placedLight = list(observation.lights).some(light => list(memory.placed_lights).some(owned =>
    String(light.target_id) === String(owned.target_id)) && workspaceLit(observation) && validPoint(light)
    && distance(observation.player, light) <= Math.min(light.radius, opportunisticRadius));
  const lantern = portableLights(observation).find(item => item.prefab === 'lantern');
  const reserveTorchCopies = lantern && lightFuel(lantern) > 0.2 ? 0 : Math.max(healthyLight(observation) || placedLight ? 0 : 1,
    2 - lightCount - Number(placedLight));
  const canLightWorksite = Boolean(lantern) || lightCount >= 2 || (lightCount > 0 && canCraftTorch);
  const preparingMachineAndPack = goal.type === 'science_and_backpack'
    && !structures.some(structure => prototypers[structure.prefab])
    && !recipes.researchlab?.buffered && !recipes.researchlab2?.buffered && count(observation, 'backpack') === 0;
  const campfire = recipes.campfire;
  const canBuildFire = campfire?.can_build && campfire.supported !== false && validPoint(campfire.placement)
    && distance(campfire.placement, observation.player) <= 3
    && (campfire.buffered || ingredients('campfire').length > 0
      && ingredients('campfire').every(ingredient => count(observation, ingredient.prefab) >= ingredient.amount));
  const reserveCampfire = !lantern && !campfire?.buffered && ['gather', 'craft', 'science_and_backpack', 'survive'].includes(goal.type)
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
  function availableWorkTool(tool) {
    if (!Object.values(toolForAction).includes(tool)) return availableItem(tool);
    const heldId = observation.inventory?.equipped?.hands?.item_id;
    return items(observation).filter(item => item.item_id && item.percent !== 0
      && (item.prefab === tool || item.prefab === upgradedTool[tool]))
      .sort((a, b) => (a.percent ?? 1) - (b.percent ?? 1)
        || Number(b.item_id === heldId) - Number(a.item_id === heldId))[0];
  }
  // A needed first tool unlocks the source that replenishes the stockpile.
  // Preserve the first usable torch; the spare and backpack can be funded later.
  const firstLightStock = prefab => lightCount ? 0 : (ingredients('torch').find(i => i.prefab === prefab)?.amount ?? 0);
  const firstPickaxe = goal.type === 'craft' && goal.recipe === 'pickaxe' && !availableWorkTool('pickaxe');
  function firstWorkToolReady(tool) {
    const cost = ingredients(tool);
    return !availableWorkTool(tool) && recipes[tool]?.can_build && recipes[tool].supported !== false && canCarry(observation, tool)
      && cost.length > 0 && cost.every(({ prefab, amount }) => count(observation, prefab) >= amount + firstLightStock(prefab));
  }
  const isEquipped = prefab => equipped(observation).some(item => item.prefab === prefab);
  const failureCount = (verb, args) => memory.failures?.[failureKey({ verb, args })] ?? 0;

  function command(verb, args, reason, extra = {}) {
    if (verb === 'eat' && observation.player.spawn_protected) return waiting('Wait for arrival protection to end so the serving can restore hunger or health.');
    if (verb === 'move_to' && !args.native_route && !args.avoid_webs && !extra.detour && (extra.navigation?.native_route || crossesObservedGap(observation, args)))
      args = { ...args, native_route: true };
    if (verb !== 'attack' && failureCount(verb, args) >= 2) return blocked(`Repeated ${verb} failure; inspect the game before retrying.`, extra);
    // Vanilla equips a newly crafted hand item into empty hands. Keep an
    // actually owned tool equipped before a nonurgent torch craft so the torch
    // lands directly in inventory instead of spending fuel during a stow step.
    if (verb === 'craft' && args.recipe === 'torch' && !atNight
      && !observation.inventory?.equipped?.hands) {
      const tool = ['pickaxe', 'axe', 'shovel', 'spear'].map(availableWorkTool)
        .find(item => item && item.percent !== 0);
      if (tool) return command('equip', { item_id: String(tool.item_id) },
        `Equip the owned ${tool.prefab} before crafting a torch into inventory.`, extra);
    }
    const destination = verb === 'move_to' ? args : args.pack_station || verb === 'wormhole_travel'
      ? list(observation.structures).find(target => String(target.target_id) === args.target_id)
      : ['harvest', 'work', 'attack', 'open_tumbleweed'].includes(verb)
      ? [...observedTargets, ...actionableThreats(observation)].find(target => String(target.target_id) === args.target_id) : null;
    if (['harvest','work','open_tumbleweed','wormhole_travel'].includes(verb)
      && destination?.approach?.reachable === false && canRouteTo(destination.route_landing)
      && distance(observation.player, destination.route_landing) > 1) {
      return command('move_to', { ...destination.route_landing, native_route: true },
        `Follow the game's land route to the visible ${destination.prefab}. ${reason}`, extra);
    }
    const threat = routeThreat(destination ?? args, extra.combat_target);
    if (threat) return obstructionPlan(destination ?? args, extra);
    if (needsLight(observation) && destination && !holdingLight
      && (verb === 'move_to' ? !(extra.workspace && workspaceLit(observation, destination)
        || hasPortableLight(observation) && bulbLightAtPlayer(observation) && !extra.combat_target && goal.type !== 'retreat')
        : !workspaceLit(observation, destination))) {
      const torch = travelLight(observation);
      if (torch) return issue('equip', { item_id: String(torch.item_id) }, 'Carry light before leaving the stationary workspace.',
        { ...extra, safety: 'light', ...(verb === 'move_to' ? { before_move: { x: args.x, z: args.z } } : {}) });
      return blocked('Recover portable light before leaving the stationary workspace.', { needs_portable_light: true });
    }
    return issue(verb, args, reason, { ...extra,
      ...(verb === 'harvest' && atNight && !holdingLight && workspaceLit(observation, destination)
        ? { workspace: { x: destination.x, z: destination.z } } : {}),
    });
  }

  function collectNearbySupply(destination) {
    const loot = nearbySupply(observation, memory.navigation, failedTargets, destination, memory);
    if (!loot) return null;
    if (workActions.has(loot.action)) return workResource(loot, loot.product, count(observation, loot.product) + 1);
    const foodSafety = carriedFoodHunger(observation) < foodReserveHunger && forageFood(observation, loot.product);
    return command('harvest', { target_id: String(loot.target_id) }, `Collect nearby ${loot.product} before continuing.`,
      { opportunistic: true, ...(foodSafety ? { safety: 'food' } : {}), ...(atNight && !holdingLight ? { workspace: { x: loot.x, z: loot.z } } : {}) });
  }

  function engage(target, reason, shelteredDefense = false) {
    if (target?.attackable !== true || target.target_id == null || !validPoint(target)) {
      return blocked('The blocking creature has no current native attack target; choose another observed route.');
    }
    const targetId = String(target.target_id);
    const override=memory.mob_policy?.targets?.[targetId] ?? memory.mob_policy?.prefabs?.[target.prefab];
    if (override==='ignore' || override==='safe') return waiting(`Keep the ${target.prefab} ${override} rule and reacquire another approach.`);
    if (canStrikeMole(observation, target)) {
      return command('attack', { target_id: targetId }, reason, { combat_target: targetId });
    }
    if (useNativeRl(memory) && !['butterfly', 'mole'].includes(target.prefab) && !isOrdinaryMonkey(target)) {
      const engaging = actionableThreats(observation).filter(t => !isOrdinaryMonkey(t) && validPoint(t)
        && distance(observation.player, t) <= 16 && (t.targeting_player === true || t.attacking === true));
      const isAg = target.prefab === 'minotaur';
      const taskMode = isAg ? 'fight_clear'
        : engaging.length > 1 ? 'fight_clear'
        : (opponent && String(opponent.target_id) === targetId && goal.type !== 'hunt') ? 'defend_only'
        : 'target_mobs';
      const targetIds = taskMode === 'fight_clear'
        ? [...new Set([targetId, ...engaging.map(t => String(t.target_id))])].slice(0, 16)
        : [targetId];
      const waypoint = taskMode === 'defend_only' && validPoint(observation.player)
        ? [observation.player.x, observation.player.z]
        : null;
      return {
        status: 'running',
        reason,
        combat_target: targetId,
        native_rl_mode: {
          backend: memory.combat_backend === 'native_lua' ? 'lua' : 'http',
          specialist: isAg ? 'ag' : 'auto',
          task_mode: taskMode,
          target_ids: targetIds,
          waypoint,
        },
      };
    }
    // When legacy RL combat backend is active, hand off general tactical combat directly to combat_rl.
    if (rlCombat && target.prefab !== 'minotaur' && !['butterfly', 'mole'].includes(target.prefab) && !isOrdinaryMonkey(target)) {
      const engaging = actionableThreats(observation).filter(t => t.prefab !== 'minotaur' && !isOrdinaryMonkey(t) && validPoint(t)
        && distance(observation.player, t) <= 16 && (t.targeting_player === true || t.attacking === true));
      const mode = engaging.length > 1 ? 'clear_hostiles'
        : (opponent && String(opponent.target_id) === targetId && goal.type !== 'hunt') ? 'defend_only'
        : 'engage_target';
      const targetIds = mode === 'clear_hostiles'
        ? [...new Set([targetId, ...engaging.map(t => String(t.target_id))])].slice(0, 16)
        : [targetId];
      const wantUrgent = ['meat', 'pigskin'];
      const optionalCandidates = [
        'monstermeat', 'smallmeat', 'silk', 'spidergland', 'gears', 'nightmarefuel',
        'houndstooth', 'redgem', 'bluegem', 'purplegem', 'goldnugget', 'batwing',
        'froglegs', 'stinger', 'honey', 'beefalowool', 'horn', 'slurtleslime',
        'twigs', 'cutgrass', 'flint', 'log', 'rocks', 'lightbulb', 'wormlight_lesser', 'panflute',
      ];
      const wantOptional = [];
      const addOptional = prefab => {
        if (!prefab || wantUrgent.includes(prefab) || wantOptional.includes(prefab)) return;
        if (wantOptional.length < 32) wantOptional.push(prefab);
      };
      if (['gather', 'hunt', 'forage_near_stairs'].includes(goal.type) && goal.product) addOptional(goal.product);
      for (const prefab of optionalCandidates) {
        if (belowStandingLimit(memory.standing_orders, prefab, count(observation, prefab))) addOptional(prefab);
      }
      const lootMode = wantOptional.length > 0 ? 'wanted' : 'urgent_only';
      return issue('attack', { target_id: targetId, backend: memory.combat_backend === 'lua' ? 'lua' : 'rl' }, reason, {
        combat_target: targetId,
        combat_mode: {
          mode,
          target_ids: targetIds,
          loot_mode: lootMode,
          want_loot_urgent: wantUrgent,
          want_loot_optional: wantOptional,
        },
      });
    }
    const weapons = target.prefab === 'mole' ? ['hambat','spear','axe','pickaxe'] : ['hambat','spear','axe','pickaxe','hammer'];
    const weapon = weapons.map(availableWorkTool).find(Boolean);
    if (!weapon) {
      if (recipes.axe?.can_build && ingredients('axe').every(item => count(observation, item.prefab) >= item.amount)) {
        return build('axe', count(observation, 'axe') + 1, [], true);
      }
      return blocked(`A usable weapon is needed to clear ${target.prefab}; gather tool ingredients along another route.`);
    }
    const light = shelteredDefense && workspaceLit(observation, target) ? null : prepareWorkspace(target, targetId);
    if (light) return { ...light, combat_target: targetId, preparing_workspace: { x: target.x, z: target.z } };
    const extra = { combat_target: targetId, ...(atNight ? { workspace: { x: target.x, z: target.z } } : {}) };
    // Prepare for long hunts before the armor swap can strand supplies in
    // the backpack. Keep the fallback weapon for an attack already underway.
    if (!opponent && !target.targeting_player && !target.attacking && ['tallbird', 'beefalo'].includes(target.prefab)
      && ['hammer', 'pickaxe', 'goldenpickaxe'].includes(weapon.prefab) && firstWorkToolReady('axe')
      && ingredients('axe').every(i => count(observation, i.prefab) >= i.amount + reserveAmount(i.prefab))) {
      return command('craft', { recipe: 'axe' }, `Make an axe before hunting the ${target.prefab}.`, extra);
    }
    if (!['butterfly','mole'].includes(target.prefab)) {
      const helmet = availableItem('footballhat');
      if (helmet && !isEquipped('footballhat')) return command('equip', { item_id: String(helmet.item_id) }, 'Equip the football helmet before combat.', extra);
      const suit = availableItem('armorwood');
      if (!helmet && suit && !isEquipped('armorwood')) {
        const pack = observation.inventory?.equipped?.body;
        if (pack?.prefab === 'backpack') {
          if (weapon.location === 'backpack' && String(observation.inventory.equipped.hands?.item_id) !== String(weapon.item_id)) {
            return command('equip', { item_id: String(weapon.item_id) }, `Take ${weapon.prefab} out of the backpack before putting on armor.`, extra);
          }
          if (suit.location === 'backpack' && observation.inventory.main_free_slots === 0) {
            return blocked('Free an ordinary inventory slot to recover the backpack after combat.');
          }
          extra.park_backpack = { target_id: String(pack.item_id), x: observation.player.x, z: observation.player.z,
            has_food: edibleItems(observation).some(item => item.location === 'backpack'),
            combat_target: targetId };
        }
        return command('equip', { item_id: String(suit.item_id) }, 'Put on the log suit before combat.', extra);
      }
    }
    if (String(observation.inventory?.equipped?.hands?.item_id) !== String(weapon.item_id)) {
      return command('equip', { item_id: String(weapon.item_id) }, `Equip ${weapon.prefab} for ${target.prefab}.`, extra);
    }
    return command('attack', { target_id: targetId }, reason, extra);
  }

  function combatEscape(target) {
    const extra = { emergency_escape: true, combat_target: String(target.target_id), safety: 'retreat' };
    let route = retreatExits(observation, memory).sort((a, b) => distance(b, target) - distance(a, target))[0];
    if (!route && caveScout && isRuinsThreat(target)) {
      // Narrow cave ground can yield a shorter widening step. Revalidate the
      // whole segment against every visible threat, just as for a full retreat.
      const origin = observation.player;
      route = list(observation.exploration_points).filter(p => p.passable === true && validPoint(p)
        && distance(origin, p) >= 2 && distance(origin, p) <= 12.01 && distance(p, target) > distance(origin, target) + 1
        && !crossesCollider(list(observation.obstacles), origin, p) && safeRetreatRoute(observation, p, false)
        && !list(memory.failed_moves).some(f => distance(f, p) < 3))
        .sort((a,b) => distance(b,target) - distance(a,target))[0];
      if (!route) return waiting('Retain the cave scout and recheck the moving threat for a safe opening.');
    }
    if (!route) return blocked('The current encounter has no observed outward escape route remaining.', extra);
    if (atNight && !holdingLight) {
      const torch = portableLights(observation)
        .sort((a, b) => lightFuel(b) - lightFuel(a))[0];
      if (!torch && caveScout && workspaceLit(observation)) return waiting('Stay inside the observed light and recheck the cave escape.');
      if (!torch) return blocked('Combat requires an escape, but no positive-fuel carried light is available for the night route.', extra);
      return command('equip', { item_id: String(torch.item_id) }, 'Use remaining torch fuel for the observed emergency escape.', extra);
    }
    if (useNativeRl(memory) && validPoint(observation.player) && validPoint(route)) {
      extra.native_rl_mode = {
        backend: memory.combat_backend === 'native_lua' ? 'lua' : 'http',
        specialist: target.prefab === 'minotaur' ? 'ag' : 'auto',
        task_mode: 'evade_escape',
        waypoint: [route.x, route.z],
        target_ids: [],
      };
      return {
        status: 'running',
        reason: `Native RL EvadeEscape from ${target.prefab} toward revealed exit.`,
        ...extra,
      };
    }
    if (rlCombat && validPoint(observation.player) && validPoint(route)) {
      const fdx = route.x - observation.player.x;
      const fdz = route.z - observation.player.z;
      const fnorm = Math.hypot(fdx, fdz);
      if (fnorm > 1e-6) {
        extra.combat_mode = { mode: 'evade_and_escape', flee_bearing: { x: fdx / fnorm, z: fdz / fnorm }, loot_mode: 'none' };
      }
    }
    return issue('move_to', { x: route.x, z: route.z },
      `Escape the still-observed ${target.prefab} along an outward route; resume the objective after clearance.`,
      { ...extra, ...(route.retreat_route ? { retreat_route: route.retreat_route } : {}) });
  }

  // Gathering a torch ingredient cannot depend on an unlit fight that needs
  // that same torch. Keep the handheld light available for a different route.
  function canClearForIngredients(threat, chain) {
    return !atNight || !chain.includes('recipe:torch') || (hasPortableLight(observation) && workspaceLit(observation, threat));
  }

  function obstructionPlan(destination, extra = {}) {
    const threat = routeThreat(destination, extra.combat_target);
    if (!threat) return blocked('The blocked approach changed; observe a fresh route before continuing.', extra);
    const detours = list(observation.exploration_points).filter(point => validPoint(point) && point.passable !== false
      && distance(point, observation.player) >= 5 && distance(point, observation.player) <= 35
      && distance(point, destination) < distance(observation.player, destination) + 4
      && !list(memory.visited).some(previous => distance(previous, point) < 5)
      && !list(memory.failed_moves).some(previous => distance(previous, point) < 5)
      && !routeThreat(point));
    detours.sort((a, b) => distance(a, destination) - distance(b, destination));
    if (detours.length) return command('move_to', { x: detours[0].x, z: detours[0].z },
      `Go around observed ${threat.prefab} to continue the resource goal.`, { ...extra, detour: true });
    if (isIdleFrog(threat) && goal.type === 'travel') return waiting('Keep the waypoint while waiting for a clear flank around the frog.');
    if (avoidedMobs.has(threat.prefab) || isSurfaceClockwork(observation, threat)) {
      return explore(`Avoid the observed ${threat.prefab} and find another approach.`, extra.deficits ?? []);
    }
    if (rlCombat && canRlEngageThreat(observation, threat, { proactive: true })) {
      const override = memory.mob_policy?.targets?.[String(threat.target_id)] ?? memory.mob_policy?.prefabs?.[threat.prefab];
      if (override !== 'ignore' && override !== 'safe') {
        return engage(threat, `Clear the observed ${threat.prefab} blocking the required resource route via RL combat, then resume the goal.`);
      }
    }
    if (rlCombat && ((!hasUsableArmor(observation) && (unarmoredAvoidMobs.has(threat.prefab) || threat.werepig === true))
      || (observation.world?.shard === 'surface' && surfaceNonClearMobs.has(threat.prefab)))) {
      return explore(`Avoid the observed ${threat.prefab} and find another approach.`, extra.deficits ?? []);
    }
    if (manageableMobs.has(threat.prefab) && threat.attackable === true) {
      return engage(threat, `Clear the observed ${threat.prefab} blocking the required resource route, then resume the goal.`);
    }
    return blocked(threatReason(threat), extra);
  }

  function huntMeat(searchTrip = false) {
    const creatures = [...list(observation.targets), ...actionableThreats(observation), ...list(observation.mobs)].filter((target, index, all) =>
      target.target_id != null && target.dead !== true && validPoint(target)
      && meatPrey.has(target.prefab)
      && !['ignore','safe'].includes(memory.mob_policy?.targets?.[target.target_id] ?? memory.mob_policy?.prefabs?.[target.prefab])
      && all.findIndex(other => String(other.target_id) === String(target.target_id)) === index);
    const isolated = creatures.filter(target => target.attackable === true && reachableTarget(target)
      && !creatures.some(other => other !== target && distance(other, target) < 15
        && !(target.prefab === 'catcoon' && other.prefab === 'catcoon' && !other.targeting_player))
      && !actionableThreats(observation).some(other => String(other.target_id) !== String(target.target_id)
        && validPoint(other) && distance(other, target) < 12)
      && !failedTargets.has(String(target.target_id))
      && !routeThreat(target, target.target_id));
    isolated.sort((a, b) => distance(a, observation.player) - distance(b, observation.player));
    if (isolated.length) return engage(isolated[0], `Hunt the observed ${isolated[0].prefab} for meat; verify the natural drops afterward.`);
    const looseMeat = returnToResource(target => target.action === 'PICKUP' && target.prefab === 'meat',
      'loose meat', [{ prefab: 'meat', amount: 1 }]);
    if (looseMeat && looseMeat.status !== 'blocked') return looseMeat;
    const remembered = returnToResource(target => target.action === 'ATTACK' && target.products.includes('meat'),
      'meat animal', [{ prefab: 'meat', amount: 1 }]);
    if (remembered) return remembered;
    for (const nest of prioritizeReturn(list(memory.navigation?.structures).filter(target => target.prefab === 'tallbirdnest'), 'resource')) {
      const route = returnTo(nest.anchor, 'Return along witnessed ground to reacquire the tallbird near its observed nest.',
        [{ prefab: 'meat', amount: 1 }], { kind: 'resource', target_id: nest.target_id });
      if (route) return route;
    }
    const trip = searchTrip && fundedTripDuringSearch();
    return trip || explore(creatures.length ? 'Observed meat animals are grouped or obstructed; look for an isolated animal.'
      : 'Look for an observed catcoon or an isolated tallbird or beefalo for meat.', [{ prefab: 'meat', amount: 1 }]);
  }

  function prepareWorkMaterials() {
    const missing = ingredients('torch').find(item => count(observation, item.prefab) < item.amount);
    if (!missing) return waiting('Keep the working torch equipped until the replacement recipe is available.');
    const plan = obtain(missing.prefab, missing.amount, ['recipe:torch'], true);
    return plan && { ...plan, safety: 'light', work_light_materials_day: observation.world.day,
      reason: `Keep enough raw materials to replace the worksite torch. ${plan.reason}` };
  }

  function prepareWorkspace(target = observation.player, combatTarget) {
    if (!atNight) return null;
    if (!validPoint(target)) return waiting('A current worksite position is required before working near night.');
    if (workspaceLit(observation, target) && (hasPortableLight(observation) || placedLight)) return null;
    const canToss = list(observation.player.skills).includes('wilson_torch_7');
    const tree = targets.find(candidate => candidate.ignitable === true && validPoint(candidate)
      && (!target.target_id || candidate.target_id !== target.target_id)
      && distance(candidate, target) >= 4 && distance(candidate, target) <= 6
      && distance(candidate, observation.player) >= 4 && distance(candidate, observation.player) <= 6);
    if (!hasPortableLight(observation)) {
      if (placedLight) return blocked('Recover the working torch before moving to a different worksite.', { needs_portable_light: true });
      const plan = build('torch', count(observation, 'torch') + 1, [], true);
      return plan && { ...plan, safety: 'light', reason: `Prepare emergency light for the worksite. ${plan.reason}` };
    }
    if (!holdingLight) {
      const torch = travelLight(observation);
      return { ...command('equip', { item_id: String(torch.item_id) }, 'Carry light while preparing the night worksite.'), safety: 'light' };
    }
    const canPlaceLantern = holdingLight.prefab === 'lantern';
    const canPlaceTorch = holdingLight.prefab === 'torch' && canToss && canLightWorksite;
    const length = distance(observation.player, target);
    // A single lit torch permits travel, but tossing it cannot light a job
    // without stranding Wilson. Settle that constraint before walking back to
    // the resource. The spare's ingredients may be outside the worksite.
    if (length > (combatTarget && canPlaceLantern ? 5 : 2) && (canPlaceLantern || canPlaceTorch || canBuildFire || stationaryLightAt(observation, target))) {
      const destination = { x: target.x + (observation.player.x - target.x) / length,
        z: target.z + (observation.player.z - target.z) / length };
      return { ...command('move_to', destination, 'Bring the torch to the observed worksite before establishing stationary light.', { combat_target: combatTarget }), safety: 'light' };
    }
    if (canPlaceLantern) {
      return { ...command('drop_light', { item_id: String(holdingLight.item_id) },
        'Set down the fueled lantern and verify its light before using the weapon or tool.', { combat_target: combatTarget }), safety: 'light' };
    }
    if (canPlaceTorch) {
      return { ...command('toss_torch', { x: observation.player.x, z: observation.player.z },
        'Place Wilson\'s lit torch at the worksite, preserving replacement light for escape.', { combat_target: combatTarget }), safety: 'light' };
    }
    if (tree) return { ...command('ignite', { target_id: String(tree.target_id) },
      'Light the currently observed isolated tree, then verify the workspace light.'), safety: 'light' };
    if (canBuildFire) {
      return { ...command('craft', { recipe: 'campfire', x: campfire.placement.x, z: campfire.placement.z },
        'Build a nearby campfire for productive night work while retaining the emergency torch.', { combat_target: combatTarget }), safety: 'light' };
    }
    if (canToss) return prepareWorkMaterials();
    return waiting('Keep the torch equipped; no verified stationary light or affordable safe worksite is available.');
  }

  function pickupBackpack(desired = 1) {
    if (count(observation, 'backpack') >= desired) return null;
    const backpack = list(observation.targets).find(target => reachableTarget(target) && target.action === 'PICKUP'
      && target.prefab === 'backpack' && target.target_id && validPoint(target));
    if (!backpack) return null;
    if (failedTargets.has(String(backpack.target_id))) {
      return blocked('The observed backpack could not be picked up; inspect inventory space before crafting another.');
    }
    const threat = routeThreat(backpack);
    if (threat) return obstructionPlan(backpack);
    return command('harvest', { target_id: String(backpack.target_id) },
      'Pick up the currently observed backpack before spending materials on another.');
  }

  const returnRoutes = new Map();
  function routeToLookout(anchor) {
    if (!memory.navigation) return null;
    if (!returnRoutes.has(anchor)) {
      returnRoutes.set(anchor, rememberedRoute(memory.navigation, observation.player, anchor, observation, {
        failedMoves: memory.failed_moves, unsafe: (from, to) => Boolean(routeThreat(to, undefined, from)),
      }));
    }
    return returnRoutes.get(anchor);
  }

  function returnTo(anchor, reason, deficits = [], returnTarget) {
    const route = routeToLookout(anchor);
    if (!route || list(memory.failed_moves).some(point => distance(point, route) < 1)) return null;
    // Searching for torch materials may itself require a daylight return.
    if (!hasPortableLight(observation) && !placedLight && ingredients('torch').length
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

  function returnToResource(matches, label, deficits, chain = [], safety = false, maxTrip = Infinity) {
    const remembered = prioritizeReturn(list(memory.navigation?.resources)
      .map(target => rememberedSource(target, memory.sources, observation.world))
      .filter(target => target && target.approach_reachable === true && matches(target)
      && !failedTargets.has(target.target_id) && !observedTargets.some(current => String(current.target_id) === target.target_id)
        && !(mushroomProducts[target.prefab] && list(observation.targets).some(current =>
          current.prefab === target.prefab && validPoint(current) && distance(current, target) < 1 && !orderedSource(current, memory.sources)))), 'resource');
    let unsafeLeg, blockedRoute;
    for (const target of remembered) {
      if (distance(observation.player, target) > maxTrip) continue;
      const lookout = routeToLookout(target.anchor);
      if (Number.isFinite(maxTrip)) {
        const anchor = memory.navigation.nodes.find(node => node.id === target.anchor);
        if (!lookout || !anchor || lookout.distance + distance(anchor, target) > maxTrip) continue;
      }
      if (!lookout) {
        // A blocked resource may still be reachable after clearing the creature
        // on its first leg. Keep looking for an open source before committing.
        if (!unsafeLeg && actionableThreats(observation).length) {
          const leg = rememberedRoute(memory.navigation, observation.player, target.anchor, observation,
            { failedMoves: memory.failed_moves });
          const mob = leg && routeThreat(leg);
          if (mob && canClearForIngredients(mob, chain) && !avoidedMobs.has(mob.prefab) && !mob.werepig
            && (mob.targeting_player || manageableMobs.has(mob.prefab) && mob.prefab !== 'pigman')) {
            unsafeLeg = leg;
          }
        }
        continue;
      }
      if (workActions.has(target.action)) {
        const tool = target.required_tool ?? toolForAction[target.action];
        if (chain.includes(`recipe:${tool}`)) continue;
        if (atNight && !(availableWorkTool(tool) && canLightWorksite && (lantern || list(observation.player.skills).includes('wilson_torch_7')))) continue;
        if (!availableWorkTool(tool)) return build(tool, 1, [...chain, `resource:${label}`], safety);
      }
      const route = returnTo(target.anchor, `Return along observed ground to look for last-seen ${label}.`, deficits,
        { kind: 'resource', target_id: target.target_id });
      if (route?.status === 'blocked') blockedRoute ??= route;
      else if (route) return route;
    }
    return unsafeLeg ? obstructionPlan(unsafeLeg, { navigation: unsafeLeg, deficits }) : blockedRoute;
  }

  function scoutWorkLandmark(product, deficits, chain, safety, matches = site => landmarkProducts[site.prefab]?.includes(product)) {
    const navigation = memory.navigation;
    const eligible = site => matches(site) && orderedSource(site, memory.sources) && validPoint(site);
    const fresh = list(observation.targets).filter(eligible);
    const same = (a, b) => a.prefab === b.prefab && distance(a, b) < 1;
    const sites = [...structures, ...fresh, ...list(navigation?.resources)]
      .filter(eligible)
      .filter((s, i, all) => all.findIndex(other => same(other, s)) === i)
      .sort((a, b) => distance(a, observation.player) - distance(b, observation.player));
    let best;
    for (const site of sites) {
      const gap = distance(observation.player, site);
      if (best && gap >= best.route.distance) break;
      const target = fresh.find(t => same(t, site));
      const blockedDirectly = target?.approach?.reachable === false && ['water', 'blocked', 'collider'].includes(target.approach.reason);
      if ((!blockedDirectly && gap <= 3) || guardSiteAt(navigation, site)) continue;
      if (target && (!workActions.has(target.action) || failedTargets.has(String(target.target_id))
        || !(target.approach?.reachable === true || target.approach?.reason === 'unrevealed' || blockedDirectly))) continue;
      if (!target && list(observation.structures).some(s => same(s, site))) continue;
      const need = landmarkSearchNeed(site);
      const landings = list(memory.work_lookouts).filter(p => p.site === need);
      const repeated = landings.filter((p, index) => landings.slice(0, index).some(old => distance(old, p) <= 2.5));
      const inspections = list(navigation?.searched).filter(s => s.need === need && distance(s, site) <= 35);
      if (inspections.length >= 3) continue;
      if (atNight && !(canLightWorksite && (lantern || list(observation.player.skills).includes('wilson_torch_7')))) continue;
      if (blockedDirectly && ['water', 'blocked'].includes(target.approach.reason) && canRouteTo(target.route_landing)) {
        return command('move_to', { ...target.route_landing, native_route: true },
          `Click the revealed ground beside the ${site.prefab} and let the game find a land route.`, { deficits });
      }
      // On an unrevealed approach the native adapter reports the last point
      // it actually checked from Wilson. Use a short prefix as one more safe
      // survey ray. The house itself never becomes a navigation waypoint.
      let view = observation;
      const prefix = target?.approach;
      if (prefix?.reason === 'unrevealed' && validPoint(prefix)) {
        const checked = distance(observation.player, prefix);
        if (checked >= 3 && checked + distance(prefix, site) <= gap + 0.1) {
          const scale = Math.min(12, checked) / checked;
          const ray = { x: observation.player.x + scale * (prefix.x - observation.player.x),
            z: observation.player.z + scale * (prefix.z - observation.player.z), passable: true };
          view = { ...observation, exploration_points: [...list(observation.exploration_points), ray] };
        }
      }
      // A blocked direct approach needs a different viewing angle. A ray on
      // the same line, even on known ground, only revisits the obstruction.
      const origin = observation.player;
      const route = stationRoute(navigation, view, site, { failedMoves: [...list(memory.failed_moves), ...repeated], unsafe: (from, to) =>
        distance(to, site) <= 2.5 || Boolean(routeThreat(to, undefined, from)), scoutLookout: lookout => !blockedDirectly
          || Math.abs((site.x-origin.x)*(lookout.z-origin.z) - (site.z-origin.z)*(lookout.x-origin.x)) >= 2 * gap });
      if (route && !repeated.some(p => distance(p, route) <= 2.5) && (!best || route.distance < best.route.distance)) best = { route, site };
    }
    if (!best) return null;
    const { route, site } = best;
    const tool = site.prefab === 'cave_entrance' ? 'pickaxe'
      : pigskinLandmarks.has(site.prefab) ? 'hammer' : site.action === 'DIG' ? 'shovel' : 'axe';
    if (chain.includes(`recipe:${tool}`)) return null;
    if (!availableWorkTool(tool)) return build(tool, count(observation, tool) + 1, chain, safety);
    return command('move_to', { x: route.x, z: route.z }, `Reach a safe lookout to check the observed ${site.prefab} for ${product}.`,
      { deficits, navigation: route, work_landmark: landmarkSearchNeed(site), ...(route.exploration ? { exploration: route.exploration } : {}),
        return_target: { kind: 'structure', target_id: String(site.target_id), anchor: site.anchor } });
  }

  function approachWormhole(mouth, reason) {
    const live = list(observation.structures).find(s => s.prefab === 'wormhole' && distance(mouth, s) < 0.5);
    if (live && failedTargets.has(String(live.target_id))) return null;
    // A web on the route can have a clear flank. A mouth with no landable point cannot.
    if (live?.map_visible === true && live.approach?.reason === 'webbed ground' && !live.route_landing) return null;
    if (live?.travel_available && live.approach?.reachable !== false && !routeThreat(live)) {
      return command('wormhole_travel', { target_id: String(live.target_id) }, reason);
    }
    if (live?.travel_available && ['water','blocked','unrevealed','collider'].includes(live.approach?.reason)
      && canRouteTo(live.route_landing) && distance(live.route_landing, observation.player) > 1)
      return command('move_to', { ...live.route_landing, native_route: true }, reason);
    const end = live?.approach;
    if (end?.reason === 'unrevealed' && validPoint(end) && distance(observation.player, end) > 3
      && !list(memory.failed_moves).some(p => distance(p, end) < 2)) {
      return command('move_to', { x: end.x, z: end.z, native_route: true }, reason);
    }
    const gap = distance(mouth, observation.player);
    if (gap <= 5) return null;
    if (gap <= 64) {
      const flank = list(observation.exploration_points).filter(p => p.web === false && p.passable === true
        && validPoint(p) && distance(p, mouth) + 2 < gap && canRouteTo(p)
        && !crossesCollider(list(observation.obstacles), observation.player, p))
        .sort((a, b) => distance(a, mouth) - distance(b, mouth))[0];
      if (flank) return command('move_to', { x: flank.x, z: flank.z, avoid_webs: true }, reason);
    }
    const route = stationRoute(memory.navigation, observation, mouth, { failedMoves: memory.failed_moves,
      unsafe: (a, b) => Boolean(routeThreat(b, undefined, a)) });
    return route && command('move_to', { x: route.x, z: route.z }, reason, { navigation: route });
  }

  function wormholePaths(destination) {
    const origin = observation.player;
    return list(memory.navigation?.wormholes).flatMap(([a, b]) => [[a, b], [b, a]])
      .map(([entry, exit]) => ({ entry, cost: distance(origin, entry) + distance(exit, destination) }))
      .filter(path => path.cost + 32 < distance(origin, destination)).sort((a, b) => a.cost - b.cost);
  }

  function wormholeShortcut(destination) {
    for (const path of wormholePaths(destination)) {
      const plan = approachWormhole(path.entry, 'Take the mapped wormhole shortcut to the known destination.');
      if (plan) return plan;
    }
    return null;
  }

  function explore(reason, deficits = [], chain = [], assessBaseSite) {
    const navigation = memory.navigation;
    const wanted = deficits.find(deficit => deficit.amount > 0)?.prefab ?? 'exploration';
    const need = resourceNeed(wanted);
    const searched = list(navigation?.searched).filter(entry => entry.need === need);
    if (observation.world?.shard === 'surface' && !assessBaseSite && !chain.includes('recipe:torch')
      && (observation.player.sanity?.current ?? 100) > 25) {
      const untried = t => t.prefab === 'wormhole' && validPoint(t)
        && !list(navigation?.wormholes).some(link => link.some(endpoint => distance(endpoint, t) < 0.5));
      const wormholes = list(observation.structures).filter(t => untried(t) && t.travel_available)
        .sort((a, b) => distance(observation.player, a) - distance(observation.player, b));
      for (const mouth of wormholes) {
        const plan = approachWormhole(mouth, 'Explore beyond the untried wormhole and map its partner on arrival.');
        if (plan) return plan;
      }
      // An earlier sighting can open a new biome after the local search
      // runs dry. Return by a witnessed pair if that shortens the walk.
      // Approach by position only. Jumping always requires a live mouth.
      if (['meat','goldnugget','pigskin','livinglog'].includes(wanted) && searched.length >= 3
        && observation.world.phase === 'day' && observation.player.sanity?.current >= 85
        && !hungry(observation, 50) && healthyLight(observation)) {
        const routes = list(navigation?.structures).filter(t => untried(t) && distance(observation.player, t) > 35
          && !hazardAtLanding(observation, navigation, t))
          .map(mouth => wormholePaths(mouth)[0] ?? { entry: mouth, cost: distance(observation.player, mouth) })
          .filter(p => p.cost <= 320 && p.cost / 6 + 25 < observation.world.time_to_night)
          .sort((a,b) => a.cost - b.cost);
        for (const path of routes) {
          const plan = approachWormhole(path.entry, `Reacquire the untried wormhole after searching for ${wanted}.`);
          if (plan) return plan;
        }
      }
    }
    const visited = [...list(memory.visited), ...list(navigation?.nodes)];
    const failed = failedLanding;
    const freshFrontiers = list(observation.fog_frontiers).filter(validPoint);
    const banks = list(observation.map_samples).filter(p => p.native_route && p.passable && !p.web);
    if (goal.type === 'explore') {
      const player = observation.player;
      const prior = list(memory.visited).findLast(point => distance(player, point) >= 7 && distance(player, point) < 65);
      const landmarks = list(navigation?.nodes);
      const surveyed = new Set(list(navigation?.surveyed));
      const candidates = [...freshFrontiers.map(f => ({ x: f.approach_x ?? f.x, z: f.approach_z ?? f.z, fog: true, native_route: f.native_route })),
        ...banks, ...list(observation.exploration_points).filter(point => point.passable && !point.web)];
      const scored = candidates.filter(point => validPoint(point) && distance(player, point) >= 5 && distance(player, point) <= 50
        && !failed(point) && !routeThreat(point) && (point.native_route || !crossesCollider(list(observation.obstacles), player, point))).map(point => {
        const gap = distance(player, point);
        const fresh = Math.min(gap, ...landmarks.map(node => distance(point, node)));
        const forward = prior ? ((player.x - prior.x) * (point.x - player.x) + (player.z - prior.z) * (point.z - player.z))
          / (distance(player, prior) * gap) : 0;
        // Estimate which region this heading opens. The actual command still
        // ends on the observed land point inside the native walking radius.
        const ahead = { x: player.x + 48 * (point.x - player.x) / gap, z: player.z + 48 * (point.z - player.z) / gap };
        const opensRegion = !surveyed.has(surveyRegion(point)) || !surveyed.has(surveyRegion(ahead));
        return { point, fresh, rank: (opensRegion ? 72 : 0) + (point.fog ? 30 : 0) + fresh + gap / 4 + 8 * forward };
      }).filter(candidate => candidate.fresh >= 5).sort((a, b) => b.rank - a.rank);
      if (scored.length) {
        const { x, z } = scored[0].point;
        return command('move_to', { x, z, native_route: true }, reason);
      }
    }
    const frontiers = list(navigation?.frontiers).filter(candidate => !failed(candidate)
      && (!list(memory.inspected_frontiers).some(inspected => distance(candidate, inspected) < 3)
        || freshFrontiers.some(current => distance(current, candidate) < 3)));
    const origin = { x: observation.player.x, z: observation.player.z };
    const avoidDropperWebs = observation.world?.shard === 'caves' && goal.type !== 'labyrinth'
      && !/^BRICK(?:_GLOW)?$/.test(observation.terrain?.terrain_type ?? '')
      ? list(observation.structures).filter(s => s.prefab === 'dropperweb' && validPoint(s))
      : [];
    const crossesDropperWeb = target => avoidDropperWebs.some(w => {
      const originDist = Math.hypot(w.x - origin.x, w.z - origin.z);
      const vx = target.x - origin.x, vz = target.z - origin.z;
      const len2 = vx * vx + vz * vz;
      const u = len2 > 1e-6 ? Math.max(0, Math.min(1, ((w.x - origin.x) * vx + (w.z - origin.z) * vz) / len2)) : 0;
      const cx = origin.x + vx * u, cz = origin.z + vz * u;
      const minDist = Math.hypot(w.x - cx, w.z - cz);
      if (originDist <= 7.5) {
        const endDist = Math.hypot(w.x - target.x, w.z - target.z);
        return (u > 1e-4 && minDist < originDist - 0.25) || endDist < originDist;
      }
      return minDist <= 7.5;
    });
    const localSearches = searched.filter(entry => distance(entry, origin) <= 40).reduce((sum, entry) => sum + entry.visits, 0);
    const localRoutes = [...banks, ...list(observation.exploration_points)].filter(candidate => validPoint(candidate)
      && candidate.passable !== false && distance(candidate, origin) <= (candidate.native_route ? 64 : 35) && distance(candidate, origin) >= 5 && !failed(candidate)
      && !crossesDropperWeb(candidate)
      && (candidate.native_route || !crossesCollider(list(observation.obstacles), origin, candidate))
      && !visited.some(previous => distance(candidate, previous) < 6));
    const candidates = [];
    const metadata = (destination, returning = false) => ({ exploration: { need, origin, destination, returning } });
    const clearSearchReturn = (anchor, ...args) => {
      const waypoint = routeToLookout(anchor);
      return waypoint && !routeThreat(waypoint) ? returnTo(anchor, ...args) : null;
    };
    const frontierPlan = candidate => {
      const fresh = currentFrontier(candidate, freshFrontiers, observation.player);
      // A local survey supersedes an unsupported old direction. Discarding an
      // intent does not claim its old unknown point is now revealed.
      if (!fresh && distance(candidate, origin) <= 48) return null;
      const destination = { kind: 'frontier', x: fresh?.x ?? candidate.x, z: fresh?.z ?? candidate.z,
        anchor: fresh ? navigation?.last ?? candidate.anchor : candidate.anchor };
      const endpoint = fresh?.native_route ? { x: fresh.x, z: fresh.z, native_route: true } : fresh && (Number.isFinite(fresh.approach_x) && Number.isFinite(fresh.approach_z)
        ? { x: fresh.approach_x, z: fresh.approach_z } : fresh);
      if (endpoint && distance(endpoint, origin) >= 3 && distance(endpoint, origin) <= (endpoint.native_route ? 64 : 35) && !failed(endpoint)) {
        if (routeThreat(endpoint) || crossesDropperWeb(endpoint) || !endpoint.native_route && crossesCollider(list(observation.obstacles), origin, endpoint)) return null;
        return command('move_to', { x: endpoint.x, z: endpoint.z, ...(endpoint.native_route && { native_route: true }) }, `${reason} Approach the observed edge of revealed terrain.`,
          { deficits, ...metadata(destination) });
      }
      const route = clearSearchReturn(candidate.anchor, `${reason} Return along observed ground to an unexplored direction.`, deficits,
        { kind: 'frontier', x: candidate.x, z: candidate.z });
      return route && { ...route, ...metadata(destination, true) };
    };
    const activeMapPrediction = memory.map_prediction && (
      memory.map_prediction.need === wanted || memory.map_prediction.need === need
      || memory.map_prediction.target === wanted || memory.map_prediction.target === need
    ) ? (memory.map_prediction.prediction ?? memory.map_prediction) : null;
    // Keep the selected lookout/endpoint through food, light and task changes.
    // Every leg still needs fresh native visibility or a witnessed graph edge.
    const held = list(navigation?.destinations).find(entry => entry.need === need)
      ?? (!list(navigation?.destinations).length && memory.return_target?.kind === 'frontier' ? memory.return_target : null);
    const heldBonus = held?.kind === 'frontier' && activeMapPrediction?.ranked_frontiers?.length
      ? lookupFrontierBonus(activeMapPrediction, held) : 0;
    const bestFrontierBonus = activeMapPrediction?.ranked_frontiers?.length
      ? Math.max(0, ...frontiers.map(c => lookupFrontierBonus(activeMapPrediction, c))) : 0;
    const mapOverridesHeld = Boolean(
      goal.type === 'find_poi' && held?.kind === 'frontier' && activeMapPrediction?.ranked_frontiers?.length
      && (
        (heldBonus < 12 && bestFrontierBonus >= 24)
        || (bestFrontierBonus >= Math.max(24, heldBonus * 1.6))
        || (distance(held, origin) > 96 && bestFrontierBonus > heldBonus + 8)
      ),
    );
    // Rerank a cave fork when another outing has left the survey behind,
    // or a moving fog edge now leads the lichen search toward visible stairs.
    // The old fork still competes if the new exits are worse or unsafe.
    const reconsiderFork = mapOverridesHeld || (caveScout && held?.kind === 'frontier' && freshFrontiers.length > 0
      && (distance(held, origin) > 48 || need === 'lichen' && list(observation.structures).some(s =>
        s.prefab === 'cave_exit' && validPoint(s) && distance(s, held) < distance(s, origin))));
    if (held && !reconsiderFork && distance(held, origin) > 3) {
      if (held.kind === 'frontier') {
        const candidate = frontiers.find(candidate => distance(candidate, held) < 3);
        const plan = candidate && frontierPlan({ ...candidate, anchor: held.anchor });
        if (plan && plan.status !== 'blocked') return plan;
      } else {
        const fresh = localRoutes.find(candidate => distance(candidate, held) < 2);
        if (fresh && !routeThreat(fresh)) return command('move_to', { x: fresh.x, z: fresh.z, ...(fresh.native_route && {native_route:true}) },
          `${reason} Continue the selected visible search route.`, { deficits, ...metadata(held) });
        const route = clearSearchReturn(held.anchor, `${reason} Return to the selected search route.`, deficits);
        if (route && route.status !== 'blocked') return { ...route, ...metadata(held, true) };
      }
    }
    if (assessBaseSite && assessBaseSite(origin).clearance <= 0) {
      const here = assessBaseSite(origin).clearance;
      const steps = list(observation.exploration_points).filter(p => validPoint(p) && p.passable === true
        && distance(p, origin) >= 4 && distance(p, origin) <= 12.01 && !routeThreat(p)
        && !crossesCollider(list(observation.obstacles), origin, p) && !failed(p))
        .map(p => ({ p, clearance: assessBaseSite(p).clearance })).sort((a, b) => b.clearance - a.clearance);
      // Overlapping exclusion circles can trap a greedy walker between two
      // scorches. Price the actual fog destination, even if the first safe
      // leg gets closer to one scorch. The held route above survives replans.
      const bestStep = Math.max(here + 1, steps[0]?.clearance ?? -Infinity);
      const exits = frontiers.map(p => ({ p, clearance: assessBaseSite(p).clearance }))
        .filter(exit => exit.clearance > bestStep)
        .map(exit => ({ ...exit, score: exit.clearance - distance(origin, exit.p) / 8 }))
        .sort((a, b) => b.score - a.score);
      for (const { p } of exits) {
        const plan = frontierPlan(p);
        if (plan && plan.status !== 'blocked') return plan;
      }
      if (steps[0]?.clearance > here + 1) return command('move_to', { x: steps[0].p.x, z: steps[0].p.z }, reason);
    }
    const scoreCaveTerrain = Object.hasOwn(caveScouts, need) ? caveSearchInterest(observation, navigation, need) : null;
    const terrainInterest = candidate => {
      if (scoreCaveTerrain) return scoreCaveTerrain(candidate);
      const terrain = candidate.terrain_class;
      if (terrain === 'marsh' && wanted !== 'reeds' && need !== 'reeds') {
        return -55 + (candidate.road === true ? 6 : 0);
      }
      const preferences = {
        cutgrass: { grassland: 20, savanna: 24 },
        food: { rocky: -42, grassland: 20, forest: 8, savanna: 5, marsh: -55 },
        goldnugget: { rocky: 32, forest: -6, savanna: -8 },
        nitre: { rocky: 32, forest: -6, savanna: -8 },
        pigskin: { forest: 14, grassland: 10 },
        livinglog: { forest: 26, rocky: -18 },
        meat: { savanna: 20, rocky: 14 },
      };
      return ((preferences[wanted] ?? preferences[need])?.[terrain] ?? 0) + (candidate.road === true ? 6 : 0);
    };
    const rank = (candidate, discovery, cost) => {
      const searchedCount = searched.filter(entry => entry.sector === searchSector(candidate)).reduce((sum, entry) => sum + entry.visits, 0);
      const novelty = discovery ? 32 : visited.length ? Math.min(16, ...visited.map(previous => distance(candidate, previous))) : 12;
      const modelBonus = discovery ? lookupFrontierBonus(activeMapPrediction, candidate) : 0;
      return terrainInterest(candidate) + novelty + modelBonus - searchedCount * 18 - cost / 8;
    };
    for (const candidate of frontiers) {
      candidates.push({ route: () => frontierPlan(candidate), score: rank(candidate, true, distance(candidate, origin)) });
    }
    // A revealed region gets a bounded local search, even across new tasks.
    // No fog nearby is only local evidence; it never declares a biome complete.
    if (localSearches < 3) for (const candidate of localRoutes) {
      if (routeThreat(candidate)) continue;
      const destination = { kind: 'local', x: candidate.x, z: candidate.z, anchor: navigation?.last };
      candidates.push({ score: rank(candidate, false, distance(candidate, origin)),
        plan: command('move_to', { x: candidate.x, z: candidate.z, ...(candidate.native_route && {native_route:true}) }, `${reason} Explore the visible local ground.`,
          { deficits, ...metadata(destination) }) });
    }
    // A fully revealed region may have no nearby fog cue. A previously walked
    // terrain transition is still a useful lookout for this need, once only.
    const seenSectors = new Set(searched.map(entry => entry.sector));
    const lookouts = list(navigation?.nodes).filter(candidate => terrainInterest(candidate) > 0
      && distance(candidate, origin) > 8 && !failed(candidate) && !seenSectors.has(searchSector(candidate)))
      .sort((a, b) => terrainInterest(b) - distance(b, origin) / 8 - terrainInterest(a) + distance(a, origin) / 8);
    const considered = new Set();
    for (const candidate of lookouts) {
      const sector = searchSector(candidate);
      if (considered.has(sector)) continue;
      considered.add(sector);
      if (considered.size > 8) break;
      const destination = { kind: 'terrain', x: candidate.x, z: candidate.z, anchor: candidate.id };
      candidates.push({ score: terrainInterest(candidate) - distance(candidate, origin) / 8, route: () => {
        const plan = clearSearchReturn(candidate.id, `${reason} Return along witnessed ground to a terrain lookout suited to ${need}.`, deficits);
        return plan && { ...plan, ...metadata(destination, true) };
      } });
    }
    // A remembered fork may require a graph search. Check routes in score
    // order so a safe fresh exit can win without routing to every old lookout.
    candidates.sort((a, b) => b.score - a.score);
    for (const candidate of candidates) {
      if (candidate.plan) return candidate.plan;
      const plan = candidate.route();
      if (plan && plan.status !== 'blocked') return plan;
    }
    const threat = localRoutes.length && routeThreat(localRoutes[0]);
    if (threat && !avoidedMobs.has(threat.prefab) && !isSurfaceClockwork(observation, threat)
      && canClearForIngredients(threat, chain)) return obstructionPlan(localRoutes[0], { deficits });
    if (atNight && chain.includes('recipe:torch') && holdingLight && hasPortableLight(observation)) {
      return { ...waiting(`Keep the torch equipped until a safe route to ${wanted} opens or daylight returns.`), deficits };
    }
    return blocked(`${reason} The bounded local search has no remaining fresh route or reachable observed fog boundary.`, { deficits });
  }

  function forageMobileSupply(product, deficits, radius = 35) {
    if (product !== 'cutgrass' && product !== 'twigs') return null;
    const source = targets.find(t => t.action === 'OPEN' && t.prefab === 'tumbleweed' && list(t.products).includes(product)
      && t.approach?.reachable === true && validPoint(t) && distance(observation.player, t) <= radius
      && !routeThreat(t) && !mobileHazardOnApproach(memory.navigation, observation.player, t));
    if (source) return command('open_tumbleweed', { target_id: String(source.target_id) },
      'Open the visible tumbleweed and look for its actual drops.', { deficits });
    if (product !== 'cutgrass') return null;
    const origin = observation.player;
    const tried = memory.startled_gekkos;
    const animals = list(observation.mobs).filter(m => m.prefab === 'grassgekko' && m.target_id != null && !m.dead && validPoint(m)
      && distance(origin, m) <= radius && !(tried && tried.day === observation.world?.day && tried.ids.includes(String(m.target_id))))
      .sort((a,b) => distance(origin,a) - distance(origin,b));
    for (const animal of animals) {
      // Stop on a client-checked walkable segment within the Gekko's seven-unit
      // startle range. Collect any shed grass as an ordinary loose pickup.
      for (const end of list(observation.exploration_points)) {
        if (!validPoint(end) || end.passable === false) continue;
        const dx = end.x - origin.x, dz = end.z - origin.z, length = Math.hypot(dx, dz);
        if (length < 2) continue;
        const forward = ((animal.x - origin.x) * dx + (animal.z - origin.z) * dz) / length;
        if (forward <= 0) continue;
        const scale = Math.min(length, Math.max(2, forward)) / length;
        const step = { x: origin.x + dx * scale, z: origin.z + dz * scale };
        if (distance(step, animal) > 5.5 || routeThreat(step) || mobileHazardOnApproach(memory.navigation, origin, step)
          || crossesCollider(list(observation.obstacles), origin, step)) continue;
        return command('move_to', step, 'Walk near the Grass Gekko so it can shed grass.',
          { deficits, startle_target: String(animal.target_id) });
      }
    }
    return null;
  }

  function obtain(prefab, desired, chain = [], safety = false) {
    const missing = Math.max(0, desired - count(observation, prefab));
    if (!missing) return null;
    const deficits = [{ prefab, amount: missing }];
    if (!canCarry(observation, prefab)) {
      return blocked(`Inventory is full; make room for ${prefab}.`, { deficits });
    }
    const source = targets.find(target => pickupActions.has(target.action) && canCarry(observation, prefab, target.count ?? 1)
      && (target.product === prefab || list(target.products).includes(prefab)));
    if (source) {
      if (atNight && !holdingLight && !workspaceLit(observation, source)) {
        const torch = travelLight(observation);
        if (torch) return { ...command('equip', { item_id: String(torch.item_id) }, 'Carry the emergency torch before leaving the lit workspace.'), safety: 'light' };
        return blocked(`It is dark; cannot safely gather ${prefab} outside stationary light.`, { deficits, needs_portable_light: true });
      }
      return command('harvest', { target_id: String(source.target_id) }, `Collect ${prefab} (${missing} still needed).`,
        { deficits, ...(atNight && !holdingLight ? { workspace: { x: source.x, z: source.z } } : {}) });
    }
    const mobile = forageMobileSupply(prefab, deficits);
    if (mobile) return mobile;
    const blockedDrops = list(observation.targets).filter(t => t.action === 'PICKUP' && t.product === prefab
      && t.approach?.reason === 'collider' && !failedTargets.has(String(t.target_id)));
    if (blockedDrops.length) {
      const step = chooseDropApproach({ ...observation, targets: blockedDrops }, blockedDrops, list(memory.failed_moves));
      if (step?.verb === 'move_to' && !routeThreat(step.args))
        return command('move_to', step.args, `Walk around the obstruction to collect the visible ${prefab}.`, { deficits });
    }
    // A twiggy tree in the dark cannot fund the very torch needed to chop it.
    // Torch ingredients can still come from ordinary pickups or lit work.
    const workForTorch = atNight && chain.includes('recipe:torch');
    const usableWork = target => workActions.has(target.action)
      && (!landmarkProducts[target.prefab] || target.approach?.reachable === true || canRouteTo(target.route_landing))
      && (!workForTorch || workspaceLit(observation, target));
    const work = targets.find(target => usableWork(target)
      && (target.product === prefab || list(target.products).includes(prefab)));
    if (work) return workResource(work, prefab, desired, chain, safety);
    if (prefab === 'charcoal') {
      const burning = burningCharcoalSites();
      const tree = burning.length < missing && isolatedCharcoalTree();
      const torch = availableItem('torch');
      if (!torch && burning.length < missing) {
        const stash = targets.find(t => t.prefab === 'torch' && t.action === 'PICKUP');
        if (stash) return command('harvest', { target_id: String(stash.target_id) }, 'Retrieve the deposited torch for the charcoal outing.');
        const route = returnToResource(t => t.prefab === 'torch' && t.action === 'PICKUP', 'deposited torch', deficits);
        if (route) return route;
      }
      if (tree) {
        if (torch) return isEquipped('torch')
          ? command('ignite', { target_id: String(tree.target_id) }, 'Ignite the currently surveyed isolated tree for charcoal.')
          : command('equip', { item_id: String(torch.item_id) }, 'Take out the torch for this isolated charcoal tree.');
        return blocked('Bring a fueled torch from base to ignite this isolated tree for charcoal.', { deficits });
      }
      if (burning.some(t => t.burning)) return waiting('Wait for the burning tree to become a charcoal-producing trunk.');
      const lookouts = list(memory.navigation?.resources).filter(t => t.charcoal_lookout != null
        && (t.action === 'OBSERVE' || torch && surfaceDaylight(observation)))
        .sort((a, b) => Number(b.action === 'OBSERVE') - Number(a.action === 'OBSERVE') || distance(a, observation.player) - distance(b, observation.player));
      for (const site of lookouts) {
        const route = returnTo(site.charcoal_lookout, 'Return to a witnessed charcoal site and inspect the tree again.', deficits);
        if (route) return route;
      }
      if (torch && surfaceDaylight(observation)) {
        // A tree beyond ignition range cannot yet have the native clearance survey.
        // Only move to inspect it. The next fresh observation must authorize lighting.
        const growth = list(observation.targets).filter(t => t.action === 'CHOP' || t.action === 'PICK');
        const neighbors = [...growth, ...list(observation.structures), ...list(observation.mobs)];
        for (const candidate of targets.filter(t => t.action === 'CHOP' && list(t.products).includes('log') && validPoint(t)
          && (distance(t, observation.player) > 12 || distance(t, observation.player) < 4))) {
          if (neighbors.some(other => other.target_id !== candidate.target_id && validPoint(other) && distance(other, candidate) <= 12)) continue;
          const vantage = list(observation.exploration_points).find(p => validPoint(p) && p.passable !== false
            && distance(p, observation.player) <= 12.01 && distance(p, candidate) >= 4 && distance(p, candidate) <= 12
            && !list(memory.visited).some(v => distance(p, v) < 3) && !list(memory.failed_moves).some(v => distance(p, v) < 3)
            && !routeThreat(p));
          if (vantage) return command('move_to', { x: vantage.x, z: vantage.z }, 'Inspect a solitary tree from a visible approach before deciding whether to light it.', { deficits });
        }
      }
    }
    // Never split fresh meat to fund another meat recipe. Only the deliberate
    // spoilage refresh above or an explicit craft can convert meat to morsels.
    const recipe = Object.entries(recipes).find(([name, value]) => !value.structure && value.supported !== false
      && (value.product ?? name) === prefab && name !== 'transmute_smallmeat'
      && (name !== 'transmute_meat' || value.can_build
        && ingredients(name).every(i => count(observation, i.prefab) >= i.amount)))?.[0];
    const useRecipe = recipe && !gathered?.has(prefab) && !chain.includes(`recipe:${recipe}`) && (recipe !== 'transmute_rocks' || recipes[recipe].can_build
      && (availableWorkTool('pickaxe') || count(observation, 'flint') >= (ingredients(recipe)[0]?.amount ?? Infinity)
        + (ingredients('pickaxe').find(i => i.prefab === 'flint')?.amount ?? 0)));
    const conversion = useRecipe && recipe === 'transmute_goldnugget';
    const missingInputs = conversion ? ingredients(recipe).filter(i => count(observation, i.prefab) < i.amount) : [];
    // Convert carried or locally available nitre. A skill alone is no reason
    // to abandon a witnessed gold deposit or search for nitre in grassland.
    if (useRecipe && missingInputs.every(i => targets.some(t => (pickupActions.has(t.action) || usableWork(t))
      && [t.product, ...list(t.products)].includes(i.prefab)))) return build(recipe, desired, chain, safety);
    const unsafeSource = observedTargets.find(target => (pickupActions.has(target.action) || usableWork(target))
      && !landmarkProducts[target.prefab]?.includes(prefab)
      && (target.product === prefab || list(target.products).includes(prefab)) && routeThreat(target));
    if (unsafeSource && canClearForIngredients(routeThreat(unsafeSource), chain)) return obstructionPlan(unsafeSource, { deficits });
    const searchingGoal = !chain.length && !safety && goal.product === prefab && ['gather', 'hunt'].includes(goal.type);
    if (prefab === 'meat') return huntMeat(searchingGoal);
    if (prefab === 'monstermeat') {
      const spider = [...actionableThreats(observation), ...observedTargets].filter(t =>
        ['spider', 'spider_warrior'].includes(t.prefab) && t.attackable === true && validPoint(t) && reachableTarget(t)
        && !routeThreat(t, t.target_id)).sort((a, b) => distance(a, observation.player) - distance(b, observation.player))[0];
      if (spider) return engage(spider, 'Fight the observed spider for the requested monster meat, then collect its actual drops.');
    }
    const route = returnToResource(target => target.products.includes(prefab)
      && !landmarkProducts[target.prefab]?.includes(prefab), prefab, deficits, chain, safety);
    if (route) return route;
    for (const input of missingInputs) {
      const conversionRoute = returnToResource(target => target.products.includes(input.prefab), input.prefab,
        [{ prefab: input.prefab, amount: input.amount - count(observation, input.prefab) }], chain, safety);
      if (conversionRoute) return conversionRoute;
    }
    if (Object.values(landmarkProducts).some(products => products.includes(prefab))) {
      const landmark = scoutWorkLandmark(prefab, deficits, chain, safety);
      if (landmark) return landmark;
    }
    return (searchingGoal && fundedTripDuringSearch()) || explore(`No collectable ${prefab} is currently observed.`, deficits, chain);
  }

  function fundedTripDuringSearch() {
    if (craftTotals.size < 2) return null;
    const stations = structures.filter(s => prototypers[s.prefab]);
    if (!stations.length) return null;
    const held = prefab => count(observation, prefab);
    const trip = fundedStationTrip({ recipes, pending: craftTotals, held,
      available: p => p === goal.product ? 0 : held(p) - reserveAmount(p),
      level: Math.max(...stations.map(s => prototypers[s.prefab])), continuing: memory.crafting_trip });
    if (!trip || trip.batch.crafts.includes(goal.product)) return null;
    const remaining = trip.goals.filter(g => held(recipes[g.recipe].product ?? g.recipe) < g.count);
    const level = Math.max(...remaining.map(g => recipes[g.recipe].technology.SCIENCE));
    if (!fitsPrototypeTrip(remaining, trip.batch, recipes, observation.inventory)) return null;
    const extra = { crafting_trip: { goals: trip.goals, missing: [] } };
    const present = list(observation.structures).some(s => prototypers[s.prefab] >= level
      && distance(s, observation.player) <= 4 && s.approach?.reachable !== false)
      && remaining.every(g => !recipes[g.recipe].needs_prototyper);
    if (present) {
      const next = trip.batch.crafts[0] ?? remaining[0].recipe;
      if (!recipes[next].can_build) return null;
      const result = build(next, held(recipes[next].product ?? next) + 1);
      return result?.status === 'running' ? { ...result, ...extra } : null;
    }
    const prior = memory.return_target?.kind === 'funded_station' ? memory.return_target.target_id : null;
    const candidates = stations.filter(s => prototypers[s.prefab] >= level)
      .sort((a, b) => Number(String(b.target_id) === prior) - Number(String(a.target_id) === prior)
        || distance(a, observation.player) - distance(b, observation.player));
    for (const station of candidates) {
      const route = stationRoute(memory.navigation, observation, station, { failedMoves: memory.failed_moves,
        unsafe: (from, to) => Boolean(routeThreat(to, undefined, from)) });
      if (route?.kind !== 'route') continue;
      return command('move_to', { x: route.x, z: route.z },
        `Return to the observed ${station.prefab} to prototype ${remaining.map(g => g.recipe).join(' and ')} before resuming the ${goal.product} search.`, {
          ...extra, navigation: route, return_target: { kind: 'funded_station', target_id: String(station.target_id), anchor: station.anchor },
          station_decision: { choice: 'return', station: { x: station.x, z: station.z }, route_cost: route.distance, local_cost: null },
        });
    }
    return null;
  }

  function workResource(work, prefab, desired, chain = [], safety = false) {
    const deficits = [{ prefab, amount: Math.max(0, desired - count(observation, prefab)) }];
    const tool = work.required_tool ?? toolForAction[work.action];
    const item = availableWorkTool(tool);
    if (!item) {
      if (prefab === 'twigs' && work.prefab === 'twiggytree' && work.approach?.reachable === true
        && observation.world?.phase === 'day' && observation.world.time_to_night > 45 && !lightCount
        && recipes.axe?.can_build && recipes.axe.supported !== false && canCarry(observation, 'axe')) {
        // On twiggy worlds a search for loose sticks can leave the forest.
        // A nearby chop repays the twig well before the first night.
        const openingPick = firstPickaxe && observation.world.shard === 'surface' && observation.world.time_to_night > 90
          && work.distance <= 12 && count(observation, 'twigs') === firstLightStock('twigs');
        if (count(observation, 'twigs') === 1 || openingPick)
          return command('craft', { recipe: 'axe' }, 'Use an axe to replenish torch materials from the reachable twiggy tree.', { deficits });
      }
      if (chain.includes(`recipe:${tool}`)) return explore(`Loose ${prefab} is needed before crafting ${tool}.`, deficits, chain);
      return build(tool, count(observation, tool) + 1, [...chain, `resource:${prefab}`], safety);
    }
    if (work.approach?.reachable === false) {
      const landing = work.route_landing;
      if (canRouteTo(landing) && distance(observation.player, landing) > 1) {
        const workspace = workspaceLit(observation, landing) ? { x: landing.x, z: landing.z } : null;
        return command('move_to', { ...landing, native_route: true },
          `Reach a clear approach to ${work.prefab} before changing equipment.`, { deficits, ...(workspace ? { workspace } : {}) });
      }
      if (tool === 'hammer')
        return blocked(`Choose a different lookout for a clear hammer approach to ${work.prefab}.`, { deficits });
    }
    const light = prepareWorkspace(work);
    if (light) return { ...light, preparing_workspace: { x: work.x, z: work.z } };
    const extra = { deficits, ...(atNight ? { workspace: { x: work.x, z: work.z } } : {}) };
    // Ordinary houses do not require an armor swap. Keep the separate
    // protection for an observed event pig or guarded worksite.
    const exposed = pigskinLandmarks.has(work.prefab) && [...list(observation.mobs), ...list(observation.threats)].some(t =>
      !t.dead && (t.prefab === 'pigguard' || t.prefab === 'pigman' && (t.frankenpig || t.werepig || t.targeting_player || t.attacking))
      && validPoint(t) && distance(t, work) <= 12);
    if (tool === 'hammer' && exposed && !isEquipped('footballhat') && !isEquipped('armorwood')) {
      const helmet = availableItem('footballhat');
      if (helmet) return command('equip', { item_id: String(helmet.item_id) }, 'Equip the helmet before exposed hammer work.', extra);
      const suit = availableItem('armorwood');
      if (suit) {
        const pack = observation.inventory?.equipped?.body;
        if (pack?.prefab === 'backpack') {
          if (item.location === 'backpack') return command('equip', { item_id: String(item.item_id) },
            'Take the hammer out of the backpack before changing body armor.', extra);
          if (atNight && !items(observation).some(i => i.location !== 'backpack' && portablePrefab(i.prefab) && lightFuel(i) > 0)) {
            return waiting('Keep the backpack on until a portable night light can be retained during the armor swap.');
          }
          if (suit.location === 'backpack' && observation.inventory.main_free_slots === 0) {
            return blocked('The log suit is inside the backpack and all ordinary slots are full; a free slot is needed to recover both items.');
          }
          extra.park_backpack = { product: prefab, desired, target_id: String(pack.item_id), x: observation.player.x, z: observation.player.z,
            anchor: memory.navigation?.last ?? null, site: { x: work.x, z: work.z },
            has_food: edibleItems(observation).some(i => i.location === 'backpack') };
        }
        return command('equip', { item_id: String(suit.item_id) }, 'Put on the log suit before hammering the exposed structure.', extra);
      }
    }
    if (String(observation.inventory?.equipped?.hands?.item_id) !== String(item.item_id)) return command('equip', { item_id: String(item.item_id) }, `Equip ${item.prefab} to ${work.action.toLowerCase()} ${work.prefab}.`, extra);
    return command('work', { target_id: String(work.target_id), ...(work.action === 'DIG' ? { action: 'DIG' } : {}) }, `${work.action} ${work.prefab}; collect its drops afterward.`, extra);
  }

  function approachPrototyper(name, recipe, nextChain, safety, committed, deficits) {
    const otherTechnology = Object.entries(recipe.technology ?? {}).filter(([kind, level]) => kind !== 'SCIENCE' && level > 0);
    if (otherTechnology.length) {
      const required = otherTechnology.map(([kind, level]) => `${kind} ${level}`).join(', ');
      return blocked(`Bring Wilson to a prototyper offering ${required} to craft ${name}.`, { deficits });
    }
    const requiredScience = Math.max(1, Number(recipe.technology?.SCIENCE) || 1);
    const known = structures.filter(s => prototypers[s.prefab] >= requiredScience)
      .sort((a, b) => distance(a, observation.player) - distance(b, observation.player))[0];
    if (known) {
      const shortcut = wormholeShortcut(known);
      if (shortcut) return shortcut;
    }
    // The fallback can clear a blocking ordinary spider or hound. The
    // hazard filter preserves an attacking, pursuing or transformed pig
    // even when a native hostile tag on its own would be insufficient.
    const threats = actionableThreats(observation);
    const hardStationThreats = threats.filter(t => !manageableMobs.has(t.prefab) || t.prefab === 'pigman' || t.werepig === true);
    const hardObservation = { ...observation, threats: hardStationThreats };
    const choice = choosePrototyper({ requiredScience, stations: structures, observation, memory,
      targets, available: prefab => Math.max(0, count(observation, prefab) - reserveAmount(prefab)
        - (committed.get(prefab) ?? 0)),
      canCarry: prefab => canCarry(observation, prefab), tool: availableItem, unsafe: (from, to) => Boolean(routeThreat(to, undefined, from)),
      hardObstruction: hardStationThreats.length < threats.length ? (from, to) => Boolean(guardSiteOnApproach(memory.navigation, from, to)
        || threatOnApproach(hardObservation, to, undefined, from)) : null });
    if (choice.kind === 'blocked') {
      return blocked('The known alchemy engine has no safe observed route or fresh scouting leg. Reacquire a route to it before prototyping.');
    }
    const decision = { choice: choice.kind === 'build' ? 'build_local' : choice.route?.kind === 'scout' ? 'scout' : 'return',
      station: choice.station ? { x: choice.station.x, z: choice.station.z } : null,
      route_cost: choice.route_cost ?? null, local_cost: choice.local_cost ?? null };
    if (choice.kind === 'build' && choice.recipe !== name) {
      const local = build(choice.recipe, 1, nextChain, safety, true, committed);
      if (local) return { ...local, station_decision: { ...decision, recipe: choice.recipe } };
    }
    if (choice.kind === 'return') {
      const { route, station } = choice;
      const reason = route.kind === 'scout'
        ? `Scout a safe connection toward the known ${station.prefab} to prototype ${name}.`
        : `Follow the safe route to the known ${station.prefab} to prototype ${name}.`;
      return command('move_to', { x: route.x, z: route.z }, reason, {
        navigation: route, ...(route.exploration ? { exploration: route.exploration } : {}),
        station_decision: decision, return_target: { kind: 'structure', target_id: String(station.target_id), anchor: station.anchor },
      });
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
    return null;
  }

  function build(requested, desired = 1, chain = [], safety = false, localStation = false, committedStock) {
    const name = recipeName(requested);
    if (name === 'backpack') {
      const pickup = pickupBackpack(desired);
      if (pickup) return pickup;
    }
    const recipe = recipes[name];
    if (!recipe) return blocked(`Recipe ${name} is not available in the current client observation.`);
    if (recipe.supported === false) return blocked(`Recipe ${name} is known, but native crafting for it is not implemented yet.`);
    const product = recipe.product ?? name;
    if (recipe.structure && !localStation && structures.some(structure => structure.prefab === product)) return null;
    if (!recipe.structure && count(observation, product) >= desired) return null;
    if (chain.includes(`recipe:${name}`) || chain.length > 12) return blocked(`Recipe dependency cycle while preparing ${name}.`);
    if (!ingredients(name).length && !recipe.can_build && !recipe.needs_prototyper) {
      return blocked(`The native builder cannot currently pay the cost of ${name}.`);
    }
    const nextChain = [...chain, `recipe:${name}`];
    const firstWorkTool = chain.at(-1)?.startsWith('resource:') && Object.values(toolForAction).includes(name) && !availableWorkTool(name);
    const firstLightOnly = firstWorkTool && (safety || firstWorkToolReady(name));
    const stockForCraft = prefab => (firstLightOnly ? firstLightStock(prefab) : !safety && name !== 'torch' ? reserveAmount(prefab) : 0)
      + (committedStock?.get(prefab) ?? 0);
    const available = prefab => count(observation, prefab) - stockForCraft(prefab);
    const firstMachine = !safety && memory.autumn_progression && name === 'researchlab'
      && (goal.type === 'science_and_backpack' || engineTrip) && !structures.some(s => prototypers[s.prefab]);
    const returning = !safety && memory.autumn_progression && !chain.length && goal.type === 'craft'
      && !recipe.known && recipe.technology?.SCIENCE === 1 && craftTotals.has(name)
      && structures.some(s => prototypers[s.prefab]) && !structuresIn(observation).some(s =>
        prototypers[s.prefab] && distance(s,observation.player) <= 4);
    // Charge the backpack once. Its existing reserve belongs to this visit,
    // while the torch and any required campfire stay out of the builder's bill.
    const visitStock = prefab => count(observation,prefab) - reserveAmount(prefab)
      + (preparingMachineAndPack ? ingredients('backpack').find(i => i.prefab === prefab)?.amount ?? 0 : 0);
    const visit = (firstMachine || returning) && scienceVisit({
      recipes, pending: craftTotals, held: prefab => count(observation,prefab), available: visitStock,
      machine: firstMachine, backpack: goal.type === 'science_and_backpack' || name === 'backpack', gathered,
    });
    const funding = visit && (visit.batch.unavailable || visit.batch.missing.length);
    if (firstMachine && funding && !recipe.buffered && recipe.can_build && !atNight
      && observation.inventory.free_slots <= 3 && failureCount('precraft',{recipe:name}) < 2)
      return command('precraft', { recipe:name }, 'Buffer the science machine to make room for house salvage. Keep it packed until the visit is funded.');
    const workTool = Object.values(toolForAction).find(tool => tool === name || upgradedTool[tool] === name);
    const trip = !chain.length && goal.type === 'craft' && name === recipeName(goal.recipe) && !recipe.structure
      && !recipe.known && recipe.technology?.SCIENCE > 0 && craftTotals.size
      ? planStationTrip({ name, desired, recipes, pending: craftTotals, available, held: prefab => count(observation, prefab),
        urgent: (workTool && !availableWorkTool(workTool) && (name === workTool || !firstWorkToolReady(workTool)))
          || ['armorwood', 'footballhat', 'spear', 'hambat', 'backpack'].includes(name),
        nearbySource: prefab => targets.some(t => (pickupActions.has(t.action) || workActions.has(t.action))
          && [t.product, ...list(t.products)].includes(prefab)) }) : null;
    const roots = funding ? visit.goals : trip?.goals.map(g => ({ recipe: g.recipe,
      count: g.count - count(observation, recipes[g.recipe].product ?? g.recipe) })) ?? [{ recipe: name }];
    const batch = funding ? visit.batch : trip?.batch ?? (name === 'researchlab2' && !recipe.buffered ? recipeBatch(recipes, roots, available, gathered) : null);
    const tripInfo = trip && !funding ? { crafting_trip: { goals: trip.goals, missing: batch.missing } } : {};
    if (batch) {
      if (batch.unavailable || batch.missing.length) {
        // Prefer nearby loose components or an authorized, hammerable house
        // when the salvage actually reduces this engine's material shortfall.
        const useful = new Set();
        for (const component of batch.components) {
          if (!targets.some(t => t.product === component || list(t.products).includes(component)) || !canCarry(observation, component)) continue;
          const withOne = recipeBatch(recipes, roots, prefab =>
            Math.max(0, (funding ? visitStock : available)(prefab)) + Number(prefab === component), gathered);
          if (batch.unavailable === component || batch.missing.some(({ prefab, amount }) =>
            (withOne.missing.find(i => i.prefab === prefab)?.amount ?? 0) < amount)) useful.add(component);
        }
        const sources = targets.filter(t => pickupActions.has(t.action) || (t.prefab === 'pighouse' && t.action === 'HAMMER'
          && t.approach?.reachable === true && availableItem('hammer')));
        const salvage = sources.find(t => pickupActions.has(t.action) && useful.has(t.product))
          ?? sources.find(t => list(t.products).some(prefab => useful.has(prefab)));
        if (salvage) {
          const prefab = useful.has(salvage.product) ? salvage.product : salvage.products.find(value => useful.has(value));
          return obtain(prefab, count(observation, prefab) + 1, nextChain, safety);
        }
        if (batch.unavailable) return blocked(`The ${name === 'researchlab2' ? 'alchemy engine' : name} still needs ${batch.unavailable}, but its refinement recipe is unavailable.`);
        const nearby = targets.find(t => batch.missing.some(i => i.prefab === t.product || list(t.products).includes(i.prefab)));
        const need = batch.missing.find(i => nearby && (i.prefab === nearby.product || list(nearby.products).includes(i.prefab))) ?? batch.missing[0];
        const plan = obtain(need.prefab, count(observation, need.prefab) + need.amount, nextChain, safety);
        return { ...plan, preparing: name, deficits: batch.missing, ...tripInfo };
      }
      if (batch.crafts.length) {
        const prototype = [name, ...batch.crafts].find(key => recipes[key].needs_prototyper && !recipes[key].can_build);
        if (prototype) {
          const access = approachPrototyper(prototype, recipes[prototype], nextChain, safety, batch.committed, []);
          if (access) return { ...access, ...tripInfo };
        }
        const next = batch.crafts[0];
        return { ...build(next, count(observation, next) + 1, nextChain, safety), ...tripInfo };
      }
    }
    const deficits = (recipe.buffered ? [] : ingredients(name)).map(ingredient => ({
      prefab: ingredient.prefab,
      amount: Math.max(0, ingredient.amount + stockForCraft(ingredient.prefab) - count(observation, ingredient.prefab)),
    })).filter(ingredient => ingredient.amount > 0);
    for (const ingredient of deficits) {
      const plan = obtain(ingredient.prefab, count(observation, ingredient.prefab) + ingredient.amount, nextChain, safety);
      if (plan) return { ...plan, preparing: name, deficits };
    }
    if (!recipe.can_build) {
      if (recipe.needs_prototyper) {
        const committed = batch?.committed ?? new Map(ingredients(name).map(i => [i.prefab, i.amount]));
        const access = approachPrototyper(name, recipe, nextChain, safety, committed, deficits);
        if (access) return { ...access, ...tripInfo };
      }
      return blocked(`The native builder cannot currently craft ${name}; check its technology and recipe requirements.`, { deficits });
    }
    let craftReason = `Craft ${name} using the native builder.`;
    if (name === 'researchlab2' || firstMachine && engineTrip) {
      const station = firstMachine ? 'science machine' : 'alchemy engine';
      const assess = (firstMachine ? surveyScienceSites : surveyBaseSites)(observation, memory.navigation);
      const placement = recipe.placement;
      const here = validPoint(placement) ? assess(placement) : { reason: 'no verified placement', clearance: Infinity };
      if (here.reason) {
        if (!recipe.buffered) {
          const light = prepareWorkspace();
          const position = { x: observation.player.x, z: observation.player.z };
          if (light) return { ...light, preparing_workspace: position };
          return command('precraft', { recipe: name },
            `Buffer the ${station} before leaving this site (${here.reason}).`,
            { preparing: name, ...(atNight ? { workspace: position } : {}) });
        }
        const reason = `Carry the buffered ${station} to a better site (${here.reason}).`;
        const surveyed = new Set();
        const sites = [];
        // Price distinct, walked sites. Recheck the native placement after
        // arrival so a remembered site never becomes a remote build command.
        for (const node of [...list(memory.navigation?.nodes)].reverse()) {
          if (distance(node, observation.player) <= 6 || !node.terrain_class) continue;
          const sector = searchSector(node);
          if (surveyed.has(sector)) continue;
          const scored = assess(node);
          if (scored.reason) continue;
          surveyed.add(sector);
          sites.push({ node, value: scored.access * 12 - distance(node, observation.player) });
        }
        for (const { node } of sites.sort((a, b) => b.value - a.value)) {
          const plan = returnTo(node.id, reason);
          if (plan) return plan;
        }
        const search = explore(reason, [{ prefab: 'base_site', amount: 1 }], nextChain, assess);
        if (search.status !== 'blocked') return search;
        // A roadless dead end can require retracing a leg to a surveyed
        // branch. Only checked corridor ends supply additional destinations.
        const endpoints = new Map();
        const grids = [...list(memory.navigation?.station_surveys), ...list(memory.navigation?.nodes).map(n => n.grid)];
        for (const grid of grids) {
          if (!grid) continue;
          for (const p of [{ x: grid.min_x, z: grid.z }, { x: grid.max_x, z: grid.z },
            { x: grid.x, z: grid.min_z }, { x: grid.x, z: grid.max_z }]) {
            if (distance(p, observation.player) > 2) endpoints.set(`${p.x}:${p.z}`, p);
          }
        }
        for (const p of [...endpoints.values()].sort((a, b) => distance(a, observation.player) - distance(b, observation.player))) {
          if (assess(p).reason) continue;
          const route = stationRoute(memory.navigation, observation, { ...p, prefab: name }, {
            failedMoves: memory.failed_moves, unsafe: (from, to) => Boolean(routeThreat(to, undefined, from)), scoutLookout: () => false,
          });
          if (route?.kind === 'route') return command('move_to', { x: route.x, z: route.z }, reason, { navigation: route });
        }
        return search;
      }
      craftReason = `Place the ${station} on surveyed ${here.terrain}.`;
      if (here.nearby.length) craftReason += ` Nearby access includes ${here.nearby.join(', ')}.`;
    }
    // Only establish stationary light when the next action really is a craft.
    // Missing ingredients and prototyper returns are travel, so preparing a
    // light before them would spend a torch and immediately abandon it.
    if (atNight && !safety && name !== 'torch') {
      const light = prepareWorkspace();
      if (light) return { ...light, preparing_workspace: { x: observation.player.x, z: observation.player.z } };
    }
    const args = { recipe: name };
    if (memory.autumn_progression && name === 'researchlab' && !structures.some(station =>
      ['firepit', 'researchlab2'].includes(station.prefab) && distance(station, observation.player) <= 12)) args.temporary = true;
    if (recipe.structure && validPoint(recipe.placement)) Object.assign(args, { x: recipe.placement.x, z: recipe.placement.z });
    return command('craft', args, craftReason, { preparing: name, deficits, ...tripInfo,
      ...(atNight && !safety && name !== 'torch' ? { workspace: { x: observation.player.x, z: observation.player.z } } : {}) });
  }

  function collectFood(reason, search = false, activePlan, desired = foodReserveHunger) {
    const source = targets.find(target => pickupActions.has(target.action) && forageFood(observation, target.product)
      && canCarry(observation, target.product, target.count ?? 1) && (search || target.distance <= opportunisticRadius));
    if (source) return { ...command('harvest', { target_id: String(source.target_id) }, reason), safety: 'food' };
    if (!search) return null;
    const carried = carriedFoodHunger(observation);
    const belly = observation.player.hunger?.current;
    const preventive = activePlan && (carried > 0 || belly >= foodReserveHunger) && belly + carried > foodReserveHunger / 2;
    if (observation.inventory?.full && ![...safeFoods, ...caveFoods].some(prefab => forageFood(observation, prefab) && canCarry(observation, prefab))) {
      return preventive ? activePlan : blocked('Inventory is full; make room for the food reserve before leaving on another outing.');
    }
    if (hungry(observation, 15)) {
      const nearbyFood = shortHunt();
      if (nearbyFood) return { ...nearbyFood, safety: 'food' };
    }
    const stockingUp = goal.type === 'provision' && carried >= foodReserveHunger;
    const remembered = returnToResource(target => pickupActions.has(target.action)
      && target.products.some(product => forageFood(observation, product)), 'food',
    [{ prefab: 'food_hunger', amount: Math.max(0, desired - carried) }], [], false, preventive || stockingUp ? preventiveFoodTrip : Infinity);
    const rememberedBlocker = remembered?.navigation && routeThreat(remembered.navigation);
    const unsupported = threat => threat && !manageableMobs.has(threat.prefab) && threat.targeting_player !== true;
    if (remembered && !(remembered.status === 'blocked' && unsupported(rememberedBlocker))) {
      return { ...remembered, safety: remembered.safety ?? 'food' };
    }
    if (preventive) {
      // Local wing pickups or a butterfly can still refill the reserve. Keep
      // a ready shopping pickup and the actual objective reason on its route.
      if (activePlan.combat_target || activePlan.command?.verb === 'harvest') return activePlan;
      return shortHunt() ?? activePlan;
    }
    const unsafe = observedTargets.find(target => pickupActions.has(target.action) && forageFood(observation, target.product)
      && routeThreat(target));
    if (unsafe) {
      const obstruction = obstructionPlan(unsafe);
      if (obstruction.status !== 'blocked' || !unsupported(routeThreat(unsafe))) return obstruction;
    }
    return { ...explore(reason, [{ prefab: 'food_hunger', amount: desired - carried }]), safety: 'food' };
  }

  function beforeDeparture(plan) {
    if (!memory.autumn_progression || memory.station_salvage || plan.crafting_trip || goal.type === 'retreat' || plan.emergency_escape
      || (plan.safety && (plan.safety !== 'food' || hungry(observation, 35) || !hungerRations(observation).length))) return plan;
    const pack = packForDeparture({ plan, observation, targets, navigation: memory.navigation, pendingRecipes: craftTotals.keys(),
      available: prefab => count(observation, prefab) - reserveAmount(prefab),
      canCarry: prefab => canCarry(observation, prefab), tool: availableItem, unsafe: routeThreat });
    return pack ? command(pack.verb, pack.args, pack.reason) : plan;
  }

  function shoppingList(selectedPlan) {
    const wanted = new Map(reserve.map(({ prefab, amount }) => [prefab, amount]));
    const recipesByProduct = new Map(Object.entries(recipes).filter(([, recipe]) => !recipe.structure && recipe.supported !== false)
      .map(([name, recipe]) => [recipe.product ?? name, name]));
    function requireProduct(prefab, amount, chain = []) {
      const before = wanted.get(prefab) ?? 0;
      wanted.set(prefab, before + amount);
      const newlyMissing = Math.max(0, before + amount - count(observation, prefab))
        - Math.max(0, before - count(observation, prefab));
      const name = recipesByProduct.get(prefab);
      // A current usable source takes priority over alternate crafting inputs.
      if (targets.some(target => (pickupActions.has(target.action) || workActions.has(target.action))
        && [target.product, ...list(target.products)].includes(prefab))) return;
      if (!newlyMissing || !name || gathered?.has(prefab) || chain.includes(name) || chain.length >= 12) return;
      const batches = Math.ceil(newlyMissing / Math.max(1, recipes[name].amount ?? 1));
      for (const ingredient of ingredients(name)) requireProduct(ingredient.prefab, ingredient.amount * batches, [...chain, name]);
    }
    function requireRecipe(name, desired = 1, localStation = false) {
      const recipe = recipes[name];
      if (!recipe || recipe.buffered || (recipe.structure && !localStation && structures.some(value => value.prefab === (recipe.product ?? name)))) return;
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
    const chosen = selectedPlan?.station_decision;
    if (chosen?.choice === 'build_local' && structures.some(station => station.prefab === chosen.recipe
      || (chosen.recipe === 'researchlab' && station.prefab === 'researchlab2'))) {
      requireRecipe(chosen.recipe, 1, true);
    }
    // These totals only influence incidental pickups/work on a trip already
    // being made. A future prototype never starts a remote resource search.
    const pending = [];
    const seekingSkins = memory.sources?.pighouse && list(memory.pending_gathers)
      .some(g => g.product === 'pigskin' && count(observation, 'pigskin') < g.count);
    for (const [name, total] of craftTotals) {
      // During an engine opening, budget boards as salvage. For a separate
      // skin trip, wait for actual drops before budgeting refined materials.
      if (name === 'researchlab2' && seekingSkins && !gathered) continue;
      const r = recipes[name];
      if (!r || r.supported === false || r.buffered || (r.structure && structures.some(s => s.prefab === (r.product ?? name)))) continue;
      const outstanding = total - count(observation, r.product ?? name);
      if (outstanding > 0) pending.push({ recipe: name, count: outstanding });
    }
    const future = recipeBatch(recipes, pending, prefab => count(observation, prefab) - reserveAmount(prefab), gathered);
    for (const [prefab, needed] of future.raw) {
      wanted.set(prefab, Math.max(wanted.get(prefab) ?? 0, needed + reserveAmount(prefab)));
    }
    for (const pending of list(memory.pending_gathers)) {
      wanted.set(pending.product, Math.max(wanted.get(pending.product) ?? 0, pending.count));
    }
    // A visible workable source tells us which tool will unlock missing goods.
    // Include its ingredients now, so a nearby flint pickup is not passed over
    // while an unrelated reserve is being filled.
    const tools = new Set(targets.filter(target => workActions.has(target.action)
      && [target.product, ...list(target.products)].some(product => count(observation, product) < (wanted.get(product) ?? 0)))
      .map(target => target.required_tool ?? toolForAction[target.action]));
    for (const tool of tools) {
      const held = availableWorkTool(tool);
      if (!held) requireRecipe(tool);
      else if (held.percent <= 0.1) requireRecipe(tool, count(observation, tool) + 1);
    }
    return wanted;
  }

  function opportunisticPickup(wanted, normalPlan) {
    const waypoint = normalPlan?.command?.verb === 'move_to' ? normalPlan.command.args : memory.shopping_waypoint;
    const goals = list(memory.pending_gathers);
    let source, bestScore = -Infinity, bestOrder = Infinity;
    for (const target of targets) {
      const held = count(observation, target.product);
      const qty = target.count ?? 1;
      const standingDrop = target.action === 'PICKUP'
        && (belowStandingLimit(memory.standing_orders, target.product, held, qty)
          || target.product === 'butterflywings' || target.product === 'butter');
      if (!pickupActions.has(target.action) || (held >= (wanted.get(target.product) ?? 0) && !standingDrop)
        || !canCarry(observation, target.product, qty, true)
        || atNight && !holdingLight && !workspaceLit(observation, target)) continue;
      const index = goals.findIndex(g => g.product === target.product);
      const order = index < 0 ? Infinity : index;
      const cost = shoppingCost(observation.player, target, waypoint, goals[index]);
      if (cost && (cost.score > bestScore || cost.score === bestScore && order < bestOrder)) {
        source = target;
        bestScore = cost.score;
        bestOrder = order;
      }
    }
    if (!source && normalPlan?.command?.verb === 'move_to') {
      for (const product of ['cutgrass', 'twigs']) {
        const held = count(observation, product);
        const limit = memory.standing_orders?.[product];
        if (!canCarry(observation, product) || !(held < (wanted.get(product) ?? 0) || limit === 'unlimited' || held < limit)) continue;
        const nearby = forageMobileSupply(product, [{ prefab: product, amount: 1 }], opportunisticRadius);
        if (nearby) return nearby;
      }
    }
    if (!source || normalPlan?.command?.args?.target_id === String(source.target_id)) return normalPlan;
    return command('harvest', { target_id: String(source.target_id) },
      `Collect nearby ${source.product} for the current shopping list before continuing the journey.`, {
        deficits: [{ prefab: source.product, amount: wanted.get(source.product) - count(observation, source.product) }],
        opportunistic: true, ...(atNight && !holdingLight ? { workspace: { x: source.x, z: source.z } } : {}),
      });
  }

  function shortHunt() {
    const prey = shortPrey({ ...observation, targets }, memory);
    if (list(observation.mobs).some(mob => (mob.attacking || mob.targeting_player)
      && mob.distance <= 10 && !Object.hasOwn(preyDrop, mob.prefab))) return null;
    const stationary = !needsLight(observation) || workspaceLit(observation);
    const lantern = observation.player?.in_light && heldLight(observation)?.prefab === 'lantern';
    const drop = targets.find(target => ['butterflywings', 'butter', 'smallmeat', 'meat'].includes(target.product)
      && target.action === 'PICKUP' && reachableTarget(target) && target.distance <= opportunisticRadius
      && (stationary || lantern && target.approach?.reachable === true)
      && canCarry(observation, target.product, target.count ?? 1));
    if (drop) return command('harvest', { target_id: String(drop.target_id) },
      'Pick up the observed food and verify the inventory gain.', { route_pickup: true });
    if (!prey || !stationary && !(lantern && prey.prefab === 'mole')) return null;
    const tools = prey.prefab === 'mole' ? ['hambat', 'spear', 'axe', 'pickaxe'] : ['hambat', 'spear', 'axe', 'pickaxe', 'hammer'];
    if (!canStrikeMole(observation, prey) && !tools.some(availableWorkTool)) return null;
    const plan=engage(prey,`Take a short ${prey.prefab} hunt, then resume the original objective.`);
    if (plan.command?.verb==='attack') plan.command.args.short_hunt=true;
    return { ...plan, opportunistic_hunt:true };
  }

  function baitAtWork(plan) {
    const verb=plan.command?.verb;
    const work=targets.find(t => String(t.target_id)===plan.command?.args.target_id);
    const staying=['harvest','work'].includes(verb) && work?.distance<=8;
    const bait=memory.mole_bait;
    const ground = list(observation.targets).find(t => String(t.target_id) === bait?.id && t.action === 'PICKUP' && reachableTarget(t));
    if (bait) {
      if (!ground || ground.distance > 8 || plan.safety || plan.combat_target || atNight || hungry(observation, 35)) return plan;
      if (!bait.killed && memory.observed_at - bait.at < moleBaitWaitMs) {
        return staying ? plan : waiting('Wait near the bait for the moleworm to surface.');
      }
      if (canCarry(observation, ground.product))
        return command('harvest', { target_id: bait.id }, 'Recover the unused bait before leaving the worksite.');
      return plan;
    }
    if (!staying || atNight || hungry(observation,35) || plan.safety || plan.combat_target) return plan;
    const mole=list(observation.mobs).find(m => m.prefab==='mole' && !m.dead && !m.attackable && m.distance<=20
      && String(m.target_id)!==memory.bait_attempt && (memory.mob_policy?.targets?.[m.target_id] ?? memory.mob_policy?.prefabs?.mole ?? m.disposition ?? 'hostile')==='hostile');
    if (!mole) return plan;
    const loose=targets.find(t => ['rocks','flint'].includes(t.product) && t.action==='PICKUP' && reachableTarget(t) && t.distance<=8);
    if (loose && loose.target_id===work.target_id) {
      const other=targets.find(t => ['twigs','cutgrass'].includes(t.product) && pickupActions.has(t.action) && t.distance<=8 && canCarry(observation,t.product));
      if (!other) return plan;
      plan=command('harvest',{target_id:String(other.target_id)},'Work the nearby patch while the moleworm approaches loose bait.');
    }
    if (loose) return { ...plan, reserve_bait:{id:String(loose.target_id),mole:String(mole.target_id),x:loose.x,z:loose.z,at:memory.observed_at} };
    const required = shoppingList(plan);
    const spare = items(observation).find(item => ['rocks', 'flint'].includes(item.prefab)
      && ['inventory', 'backpack'].includes(item.location)
      && count(observation, item.prefab) > Math.max(1, required.get(item.prefab) ?? 0));
    return spare ? command('drop_item',{item_id:String(spare.item_id)},'Place one spare mineral while working near the witnessed moleworm.',{bait_for:String(mole.target_id)}) : plan;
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
    return pickup !== plan ? shortHunt() ?? pickup : shortHunt() ?? plan;
  }

  function opportunisticWork(wanted, normalPlan) {
    // With the only torch on the ground, the trip resumes as a request for
    // portable light. Finish the work that torch already covers before pickup.
    const leavingWorksite = normalPlan.needs_portable_light && placedLight;
    if ((normalPlan.command?.verb !== 'move_to' && !normalPlan.before_move && !leavingWorksite)
      || normalPlan.combat_target || normalPlan.detour) return normalPlan;
    const wantedDrop = (target, product) => count(observation, product) < (wanted.get(product) ?? 0)
      && canCarry(observation, product, target.action === 'DIG' && mushroomProducts[target.prefab] ? 2 : 1, true);
    const source = targets.find(target => (['CHOP', 'MINE'].includes(target.action)
      || target.action === 'HAMMER' && target.prefab === 'pighead' && availableWorkTool('hammer')
      || target.action === 'DIG' && (mushroomProducts[target.prefab] || landmarkProducts[target.prefab]?.includes('livinglog'))) && validPoint(target)
      && [target.product, ...list(target.products)].some(prefab => wantedDrop(target, prefab))
      && (() => {
        const tool = target.required_tool ?? toolForAction[target.action];
        // A directly reachable twiggy tree can replace the twig spent on its
        // axe. Finish that useful work instead of scouting for loose tool
        // ingredients. Other incidental work stays within the normal radius.
        if (distance(target, observation.player) > opportunisticRadius
          && !(target.approach?.reachable === true && ingredients(tool).some(({ prefab }) =>
            (target.product === prefab || list(target.products).includes(prefab)) && count(observation, prefab) < reserveAmount(prefab)))) return false;
        const owned = availableWorkTool(tool);
        if (!owned && !firstWorkToolReady(tool)) return false;
        // A future wood requirement must not spend the flint we are still
        // collecting for the first pickaxe. Required work is planned earlier.
        if (!owned && tool === 'axe' && goal.recipe === 'pickaxe' && !availableWorkTool('pickaxe')) return false;
        if (!atNight) return true;
        // Routine stocking can wait for daylight. Keep carried light on a
        // journey unless this tree addresses a deficit in the current plan.
        if (holdingLight && target.action === 'CHOP') {
          const yields = [target.product, ...list(target.products)];
          const needed = list(normalPlan.deficits).some(need => need.amount > 0 && yields.includes(need.prefab))
            || list(memory.pending_gathers).some(need => yields.includes(need.product) && count(observation, need.product) < need.count);
          if (!needed) return false;
        }
        if (workspaceLit(observation, target) && (hasPortableLight(observation) || placedLight)) return true;
        // Optional work must never search for setup ingredients or place a
        // light solely to craft a tool before moving to a different worksite.
        if (!owned) return false;
        const toss = Boolean(lantern) || list(observation.player.skills).includes('wilson_torch_7') && canLightWorksite;
        return hasPortableLight(observation) && (toss || canBuildFire);
      })());
    if (!source) return normalPlan;
    const prefab = [source.product, ...list(source.products)].find(product => wantedDrop(source, product));
    const plan = workResource(source, prefab, wanted.get(prefab));
    return plan ? { ...plan, opportunistic_work: String(source.target_id) } : normalPlan;
  }

  // Torch fuel burns whenever equipped, including daytime and dusk. Stow it
  // before goal completion or another journey, not only when a tool is needed.
  const charcoalNeeded = goal.type === 'gather' && goal.product === 'charcoal' ? goal.count
    : goal.type === 'craft' && goal.recipe === 'cookpot' && !recipes.cookpot?.buffered && !structures.some(s => s.prefab === 'cookpot')
      ? ingredients('cookpot').find(i => i.prefab === 'charcoal')?.amount : 0;
  if (holdingLight?.prefab === 'torch' && surfaceDaylight(observation) && charcoalNeeded > count(observation, 'charcoal')
    && !opponent && !hungry(observation, 35) && burningCharcoalSites().length < charcoalNeeded - count(observation, 'charcoal')
    && !targets.some(t => t.product === 'charcoal' || list(t.products).includes('charcoal'))) {
    const isolated = isolatedCharcoalTree();
    if (isolated) return command('ignite', { target_id: String(isolated.target_id) },
      'Ignite the currently surveyed isolated tree for charcoal before stowing the torch.');
  }
  const stow = daylightStow(observation, holdingLight);
  if (stow) {
    return { ...command(stow.verb, stow.args,
      `Stow the ${holdingLight.prefab} in inventory while natural light covers Wilson.`), safety: 'stow_light' };
  }

  const canReturnToStairs = goal.type === 'forage_near_stairs' && memory.forage_stairs && hasPortableLight(observation) && !opponent;
  if (observation.world?.shard === 'caves' && holdingLight?.prefab === 'torch' && lightFuel(holdingLight) <= 0.15
    && lightCount === 1 && canCraftTorch && !bulbLightAtPlayer(observation) && !opponent && !pursuer && canCarry(observation, 'torch')) {
    return command('craft', { recipe: 'torch' }, 'Make a spare before the last burning torch goes out.', { safety: 'light' });
  }
  const caveExpedition = observation.world?.shard === 'caves' && (caveScout || ['travel', 'explore', 'labyrinth', 'find_poi'].includes(goal.type)
    || (goal.type === 'gather' && goal.product === 'cutlichen'));
  const passing = caveExpedition && cavePursuit(observation);
  const safeCaveSupplies = caveExpedition && !opponent && !pursuer && !passing;
  if (caveExpedition && !opponent && !pursuer) {
    const lamp = items(observation).find(i => i.prefab === 'lantern' && i.item_id && Number.isFinite(i.percent));
    const fuel = items(observation).find(i => i.prefab === 'lightbulb' && i.item_id);
    if (lamp && lamp.percent <= (passing ? 0.2 : 0.65) && fuel) {
      return command('refuel_lantern', { item_id: String(lamp.item_id), fuel_id: String(fuel.item_id) },
        'Refuel the lantern with carried fuel before travelling farther.', { safety: 'light' });
    }
  }
  function caveSupply(product, preferYield = false, maxDistance = 12) {
    if (!canCarry(observation, product)) return;
    const webs = observation.world?.shard === 'caves' && !/^BRICK(?:_GLOW)?$/.test(observation.terrain?.terrain_type ?? '')
      ? list(observation.structures).filter(s => s.prefab === 'dropperweb' && validPoint(s))
      : [];
    const sources = targets.filter(t => t.product === product && pickupActions.has(t.action) && t.approach?.reachable === true
      && validPoint(t) && distance(t, observation.player) <= maxDistance && !routeThreat(t)
      && !webs.some(w => distance(w, t) <= 7.5));
    if (preferYield) sources.sort((a, b) => bulbYield(b) - bulbYield(a));
    return sources[0];
  }
  function collectCaveSupply(source, reason) {
    if (!source) return;
    if (!holdingLight && !workspaceLit(observation, source)) {
      const light = travelLight(observation);
      if (light) return command('equip', { item_id: String(light.item_id) }, 'Equip carried light to reach the cave supply.', { safety: 'light' });
      return;
    }
    return command('harvest', { target_id: String(source.target_id) }, reason,
      { ...(holdingLight ? {} : { workspace: { x: source.x, z: source.z } }) });
  }
  if (atNight && !healthyLight(observation) && !canCraftTorch && !placedLight && !canReturnToStairs) {
    const workspace = { x: observation.player.x, z: observation.player.z };
    if (workspaceLit(observation)) {
      if (opponent) return workspaceLit(observation, opponent)
        ? engage(opponent, 'Defend against the currently engaged opponent inside verified emergency light.', true)
        : combatEscape(opponent);
      if (holdingLight) return command('unequip', { item_id: String(holdingLight.item_id) },
        'Stow the partial torch once emergency stationary light is verified, preserving its remaining fuel.', { workspace });
      const meal = mealToEat(observation);
      if (meal?.location === 'beard' && !pursuer && goal.type !== 'retreat') return command('beard_transfer', { direction: 'withdraw', item_id: String(meal.item_id) }, 'Withdraw the selected beard ration and recheck the carried stack.', { safety: 'food', workspace });
      if (meal && goal.type !== 'retreat' && !pursuer) return command('eat',
        { item_id: String(meal.item_id) }, 'Eat carried food while sheltering inside the verified light.',
        { safety: 'food', workspace });
      const missing = new Set(ingredients('torch').filter(ingredient => count(observation, ingredient.prefab) < ingredient.amount)
        .map(ingredient => ingredient.prefab));
      const local = targets.find(target => pickupActions.has(target.action) && workspaceLit(observation, target)
        && canCarry(observation, target.product) && (missing.has(target.product)
          || (carriedFoodHunger(observation) < foodReserveHunger && forageFood(observation, target.product))));
      if (local) return command('harvest', { target_id: String(local.target_id) },
        'Collect food or missing torch inputs without leaving the verified emergency light.',
        { workspace: { x: local.x, z: local.z } });
      return waiting('Remain inside the verified stationary light until dawn or fresh portable light is available.');
    }
    // A partial torch buys setup time, but never licenses exploration. Keep a
    // held positive-fuel torch rather than bouncing between low-fuel copies.
    if (!holdingLight) {
      const partial = portableLights(observation)
        .sort((a, b) => lightFuel(b) - lightFuel(a))[0];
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
    if (holdingLight && canBuildFire) {
      const obstruction = routeThreat(campfire.placement, opponent?.target_id);
      if (obstruction) return blocked(`The emergency campfire placement has an obstructed approach. ${threatReason(obstruction)}`);
      return { ...command('craft', { recipe: 'campfire', x: campfire.placement.x, z: campfire.placement.z },
        'Build one immediately affordable campfire under the remaining torch light, then shelter until dawn.',
        { combat_target: opponent?.target_id }), safety: 'light' };
    }
    if (opponent) return combatEscape(opponent);
    if (holdingLight) return waiting('Keep the remaining torch lit; no affordable visible campfire placement or fresh torch is ready.');
    return blocked('It is dark with no positive-fuel torch, covering stationary light, or craftable fresh torch.');
  }

  // Light has a shorter failure window than hunger. Finish these actions before
  // any harvesting, work, or travel, including at the end of a successful goal.
  if (needsLight(observation) && (!workspaceLit(observation) || (!hasPortableLight(observation) && !placedLight)
    || goal.type === 'retreat')) {
    const torch = travelLight(observation);
    if (!holdingLight) {
      if (torch) return { ...command('equip', { item_id: String(torch.item_id) }, `Equip a ${torch.prefab} before continuing in darkness.`), safety: 'light' };
      const plan = build('torch', count(observation, 'torch') + 1, [], true);
      if (plan) return { ...plan, safety: 'light' };
    }
  }

  if (goal.type === 'retreat') {
    const origin = observation.player;
    if (!validPoint(origin)) return blocked('Retreat requires a current player position.');
    const threats = actionableThreats(observation);
    if (threats.some(threat => !validPoint(threat))) return blocked('Retreat requires positions for all observed threats.');
    if (threats.every(threat => distance(origin, threat) >= 35
      && !(avoidedMobs.has(threat.prefab) && threat.targeting_player === true))) {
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
    if (observation.world?.shard === 'caves' && observation.player.in_light !== false) {
      const hpNow = observation.player.health.current;
      const sanityNow = observation.player.sanity?.current ?? 200;
      const budget = hpNow <= 35 ? spareSanity(observation, 0.05) : spareSanity(observation, 0.20);
      const allowSanityCost = hpNow <= 65 || sanityNow <= 35;
      const caveHeal = ['cave_banana', 'blue_cap', 'cutlichen'].map(prefab => items(observation).find(item => item.prefab === prefab
        && item.item_id && item.can_eat === true && item.location !== 'equipped'
        && item.health_value > 0 && item.perish_percent !== 0
        && (prefab === 'cave_banana'
          || (Number.isFinite(item.sanity_value) && (-item.sanity_value <= budget || allowSanityCost)
            && (prefab !== 'cutlichen' || hpNow <= 60))))).find(Boolean);
      if (caveHeal) return command('eat', { item_id: String(caveHeal.item_id) },
        `Eat ${caveHeal.prefab} during cave health recovery; verify the resulting vitals.`, { safety: 'food' });
    }
  }

  if (pursuer && !soloDefense) return combatEscape(pursuer);
  if (opponent) return engage(opponent, `Clear the observed ${opponent.prefab} targeting or immediately blocking the player, then resume the current goal.`);

  // A serious injury can justify using some of the usual sanity reserve.
  // Only eat between legs, with light, no pursuit and a known cost.
  if (safeCaveSupplies && observation.player.health?.current <= 70 && observation.player.in_light
    && !observation.player.moving && !observation.local_control?.passage?.defense_owns_movement
    && !list(observation.mobs).some(m => !m.dead && (m.targeting_player || m.attacking && m.distance <= 10))) {
    const hpNow = observation.player.health.current;
    const criticalHp = hpNow <= 35;
    const lowSanityEmergency = hpNow <= 65 && (observation.player.sanity?.current ?? 200) <= 35;
    const budget = criticalHp ? spareSanity(observation, 0.05) : spareSanity(observation, 0.20);
    const freeHeal = ['butter', 'butterflywings', 'cave_banana', 'carrot'].map(prefab => items(observation).find(
      item => item.prefab === prefab && item.item_id && item.can_eat === true && item.location !== 'equipped'
        && item.health_value > 0 && item.perish_percent !== 0 && (item.sanity_value ?? 0) >= 0)).find(Boolean);
    if (freeHeal) return command('eat', { item_id: String(freeHeal.item_id) }, `Eat ${freeHeal.prefab} at a clear cave stop to recover health without losing sanity.`, { safety: 'food' });
    const cap = items(observation).find(item => item.prefab === 'blue_cap' && item.item_id && item.can_eat
      && item.health_value > 0 && item.perish_percent !== 0 && Number.isFinite(item.sanity_value) && (-item.sanity_value <= budget || criticalHp || lowSanityEmergency));
    if (cap) return command('eat', {item_id: String(cap.item_id)}, 'Heal at a clear cave stop while retaining a fifth of maximum sanity.', { safety: 'food' });
    if (hpNow <= 60) {
      const lichenHeal = items(observation).find(item => item.prefab === 'cutlichen' && item.item_id && item.can_eat === true
        && item.health_value > 0 && item.perish_percent !== 0 && Number.isFinite(item.sanity_value)
        && (-item.sanity_value <= budget || criticalHp || lowSanityEmergency));
      if (lichenHeal) return command('eat', { item_id: String(lichenHeal.item_id) }, 'Eat cutlichen at a clear cave stop to recover low health.', { safety: 'food' });
    }
  }

  const meal = passing && !hungry(observation, 15) ? null : mealToEat(observation);
  if (safeCaveSupplies && goal.type !== 'labyrinth') {
    const lichen = items(observation).find(item => item.prefab === 'cutlichen' && item.can_eat === true && item.item_id);
    const picked = count(observation, 'cutlichen');
    const patch = caveSupply('cutlichen');
    const phase = observation.world.nightmare_phase;
    const safeMeal = !phase || phase === 'calm'
      || !list(observation.structures).some(s => ['monkeybarrel', 'nightmarelight'].includes(s.prefab)
        && validPoint(s) && distance(s, observation.player) <= 35);
    // Check each serving. Even without a better ration, a day's hunger
    // in the stomach buys time to wait for food or sanity recovery. At
    // zero sanity Wilson can finish a meal without paying another penalty.
    const cost = lichen?.sanity_value ?? -5;
    const spareLichen = (lichen || patch) && caveMealBudget(observation) < -cost;
    const costlyTopUp = !hungry(observation, foodReserveHunger)
      && observation.player.sanity?.current !== 0 && !canSpendSanity(observation, cost);
    if (lichen && !spareLichen && !costlyTopUp && safeMeal && hungry(observation, 140)
      && (memory.lichen_meal || (hungry(observation, 35) && !meal) || picked >= 10 || (picked >= 5 && (!patch || spoilsSoon(lichen))))) {
      return command('eat', { item_id: String(lichen.item_id) }, 'Eat through the gathered lichen batch while there is room for hunger.', { safety: 'food', lichen_meal: true });
    }
    const requested = goal.type === 'gather' && goal.product === 'cutlichen' && picked < goal.count;
    if (patch && (requested || !spareLichen && (!costlyTopUp || picked < 5)) && picked < 20 && hungry(observation, 135)) {
      const forage = collectCaveSupply(patch, 'Gather lichen into a batch before eating.');
      if (forage) return forage;
    }
  }

  const parked = memory.parked_backpack;
  const hungryForPackedFood = parked?.has_food && hungry(observation, 35) && !meal
    && targets.some(t => t.prefab === 'backpack' && String(t.target_id) === parked.target_id && t.approach?.reachable === true);
  const stocked = goal.type === 'provision' && carriedFoodHunger(observation) >= goal.hunger
    || goal.type === 'gather' && count(observation, goal.product) >= goal.count;
  if (meal?.location === 'beard' && (!stocked || hungry(observation, 35)))
    return command('beard_transfer', { direction: 'withdraw', item_id: String(meal.item_id) }, 'Withdraw the selected beard ration and recheck its carried item ID.', { safety: 'food' });
  if (meal?.prefab === 'meat' && meal.location !== 'beard' && (!stocked || hungry(observation, 35)) && !hungry(observation, 15) && observation.player.health?.current < 145) {
    const fire = structures.find(s => ['firepit', 'campfire'].includes(s.prefab) && (s.distance ?? distance(observation.player, s)) <= 4
      && list(observation.lights).some(light => String(light.target_id) === String(s.target_id)));
    if (fire) return command('cook_meat', { item_id: String(meal.item_id), target_id: String(fire.target_id) }, 'Cook one surplus regular meat at the lit fire.', { safety: 'food' });
  }
  if (meal && (!stocked || hungry(observation, 35))) return command('eat', { item_id: String(meal.item_id) }, spoilsSoon(meal)
    ? `Eat the perishing ${meal.prefab} while it still supplies hunger.`
    : `Eat ${meal.prefab} to maintain hunger.`, { safety: 'food' });
  if (observation.world?.shard === 'caves' && goal.type !== 'labyrinth' && goal.recipe !== 'hambat'
    && !hungry(observation, 15) && !immediateThreat(observation) && observation.inventory?.beard?.slots > 0) {
    const beardItems = list(observation.inventory.beard.items);
    const beardHasRoom = beardItems.length < observation.inventory.beard.slots
      || beardItems.some(item => item.prefab === 'meat');
    const looseMeatStack = beardHasRoom && items(observation).find(item => item.prefab === 'meat' && item.item_id
      && ['inventory', 'backpack'].includes(item.location) && item.perish_percent !== 0);
    if (looseMeatStack) {
      return command('beard_transfer', { direction: 'store', item_id: String(looseMeatStack.item_id) },
        'Re-stow loose meat inside Wilson’s beard in Caves to prevent Bunnyman aggro.', { safety: 'food' });
    }
  }
  if (goal.type === 'labyrinth') {
    if (hungry(observation, 35) && !carriedFoodHunger(observation)) return blocked('Resupply before the next Labyrinth crossing.');
    if (!holdingLight) {
      const light = travelLight(observation);
      return light ? command('equip', { item_id: String(light.item_id) }, 'Carry light throughout the Labyrinth crossing.', { safety: 'light' })
        : blocked('Recover portable light before entering the Labyrinth.');
    }
    const plan = labyrinthStep(observation, goal, memory);
    if (!plan.command) return plan;
    if (routeThreat(plan.command.args)) return blocked('The next Labyrinth step leads into an observed threat.');
    return command(plan.command.verb, plan.command.args, plan.reason);
  }
  const hasCaveFallbackRations = observation.world?.shard === 'caves' && (
    items(observation).some(item => item.item_id && item.can_eat !== false && item.perish_percent !== 0
      && item.hunger_value > 0 && item.prefab !== 'monstermeat' && !(item.health_value < 0))
    || list(observation.inventory?.beard?.items).some(item => item.item_id && item.perish_percent !== 0
      && item.hunger_value > 0 && item.prefab !== 'monstermeat' && !(item.health_value < 0))
  );
  if (hungry(observation, 35) && !hungryForPackedFood && !carriedFoodHunger(observation) && !hasCaveFallbackRations) {
    if (goal.type !== 'forage_near_stairs') {
      const caveGuided = observation.world?.shard === 'caves' && (goal.type === 'travel' || goal.type === 'find_poi');
      const localFood = caveGuided ? collectFood('Hunger is low; collect nearby food before continuing.', false) : null;
      if (localFood) return foodOuting(localFood);
      if (!caveGuided) return foodOuting(collectFood('Hunger is low; collect food before continuing.', true));
    }
  }
  const transmutation = !passing && meatTransmutation(observation, recipes);
  if (transmutation) return transmutation;
  if (safeCaveSupplies) {
    const hpCave = observation.player.health?.current ?? 150;
    const blueCapTarget = hpCave <= 105 ? 6 : 3;
    if (count(observation, 'blue_cap') < blueCapTarget) {
      const forage = collectCaveSupply(caveSupply('blue_cap', false, hpCave <= 75 ? 18 : 12),
        'Collect nearby open blue caps for cave healing.');
      if (forage) return forage;
    }
    if (count(observation, 'wormlight_lesser') < 2) {
      const forage = collectCaveSupply(caveSupply('wormlight_lesser'), 'Collect a dry glow berry for temporary emergency light.');
      if (forage) return forage;
    }
    if (items(observation).some(item => item.prefab === 'lantern') && count(observation, 'lightbulb') < 20) {
      const forage = collectCaveSupply(caveSupply('lightbulb', true), 'Build a 20-bulb reserve for the cave expedition.');
      if (forage) return forage;
    }
  }
  if (!passing && observation.player.health?.current < 130) {
    const healing = edibleItems(observation).find(item => ['butterflywings', 'butter'].includes(item.prefab) && item.health_value !== 0);
    if (healing) return { ...command('eat', { item_id: String(healing.item_id) }, 'Use carried butterfly food for healing before continuing.'), safety: 'food' };
    const cap = caveScout && edibleItems(observation).find(item => item.prefab === 'blue_cap' && item.health_value > 0);
    if (cap) return command('eat', { item_id: String(cap.item_id) }, 'Use a blue cap for healing at its observed sanity cost.', { safety: 'food' });
  }

  const looseMeat = targets.find(target => target.product === 'meat' && target.action === 'PICKUP'
    && target.approach?.reachable === true && !failedTargets.has(String(target.target_id))
    && (!parked || !parked.combat_target && !parked.product && !hungryForPackedFood
      && validPoint(target) && distance(observation.player,target) <= opportunisticRadius && !routeThreat(target))
    && canCarry(observation, 'meat', target.count ?? 1, Boolean(parked))
    && belowStandingLimit(memory.standing_orders, 'meat', count(observation, 'meat'), target.count ?? 1));
  if (looseMeat && !immediateThreat(observation)) {
    return command('harvest', { target_id: String(looseMeat.target_id) }, 'Collect reachable big meat before leaving for the next objective.');
  }

  const bat = availableItem('hambat'), spear = availableItem('spear');
  if (memory.autumn_progression && goal.recipe !== 'hambat' && observation.player.in_light !== false
    && !immediateThreat(observation) && spear?.percent !== 0 && bat?.weapon_damage < spear?.weapon_damage) {
    if (bat.location === 'equipped') return command('equip', { item_id: String(spear.item_id) }, 'Switch to the stronger spear before setting down the stale Ham Bat.');
    if (['inventory', 'backpack'].includes(bat.location)) return command('drop_item', { item_id: String(bat.item_id) }, 'Set down the stale Ham Bat and keep the stronger spear.');
  }

  if ((goal.product === 'livinglog' || memory.autumn_progression && belowStandingLimit(memory.standing_orders, 'livinglog', count(observation, 'livinglog')))
    && canCarry(observation, 'livinglog') && !immediateThreat(observation)) {
    const drop = targets.find(t => t.product === 'livinglog' && t.action === 'PICKUP' && distance(t, observation.player) <= opportunisticRadius
      && (count(observation, 'livinglog') < (goal.product === 'livinglog' ? goal.count : Infinity) || list(memory.dug_living_logs).includes(String(t.target_id))));
    if (drop) return command('harvest', { target_id: String(drop.target_id) }, 'Pick up the living log beside the worked tree.');
    const stump = list(observation.targets).find(t => t.action === 'DIG' && landmarkProducts[t.prefab]?.includes('livinglog')
      && validPoint(t) && distance(t, observation.player) <= opportunisticRadius && !failedTargets.has(String(t.target_id))
      && (reachableTarget(t) || t.approach?.reason === 'collider') && !routeThreat(t));
    if (stump && availableWorkTool('shovel')) return workResource(stump, 'livinglog', count(observation, 'livinglog') + 1);
  }

  if (goal.type === 'prepare_cave_entry') {
    const mouth = list(observation.structures).find(t => t.prefab === 'cave_entrance_open' && t.travel_available === true
      && validPoint(t) && distance(t, observation.player) <= 9);
    if (observation.world?.shard !== 'surface' || !mouth) return blocked('Prepare the cave pack beside an open surface sinkhole.');
    if (opponent || nearbyPassageMobs(observation, true).length) return waiting('Wait for a clear moment to set gear beside the sinkhole.');
    const packed = item => item.item_id && ['inventory', 'backpack'].includes(item.location);
    const suit = head?.prefab === 'footballhat' && head.percent > 0 && observation.inventory.equipped?.body?.prefab === 'backpack'
      && items(observation).find(item => item.prefab === 'armorwood' && packed(item));
    const shovel = items(observation).find(item => ['shovel','goldenshovel'].includes(item.prefab) && item.item_id);
    const spare = suit || shovel;
    if (!spare) return { status: 'succeeded', reason: 'The cave pack is ready at the surface sinkhole.' };
    if (packed(spare)) return command('drop_item', { item_id: String(spare.item_id) }, `Leave the ${spare.prefab} beside the open sinkhole.`);
    const replacement = items(observation).find(item => ['hambat','pickaxe','goldenpickaxe'].includes(item.prefab) && packed(item) && item.percent !== 0);
    return replacement ? command('equip', { item_id: String(replacement.item_id) }, 'Free the equipped shovel for the surface cache.')
      : command('unequip', { item_id: String(spare.item_id) }, 'Stow the shovel before leaving it beside the sinkhole.');
  }
  if (goal.type === 'forage_near_stairs') {
    if (!holdingLight && !(hasPortableLight(observation) && bulbLightAtPlayer(observation))) {
      const light = travelLight(observation);
      if (!light) return blocked('Carry a fueled light before foraging beyond the cave stairs.');
      return command('equip', { item_id: String(light.item_id) }, 'Keep a light equipped while harvesting the bulb plants.', { safety: 'light' });
    }
    const returnReason = hungry(observation, 35) ? 'Food is needed before exploring farther.'
      : !healthyLight(observation) ? 'Portable light is running low.' : null;
    return forageNearStairs(observation, goal, memory, targets, (from, to) => Boolean(routeThreat(to, undefined, from)), command, returnReason);
  }

  if (caveScout) {
    const supplies = carriedFoodHunger(observation);
    if (supplies < 2 * foodReserveHunger) {
      const nearby = collectFood('Pick up food along the cave route.', false);
      if (nearby) return nearby;
    }
    if (supplies + observation.player.hunger?.current < 2 * foodReserveHunger || memory.returning_to_stairs) {
      const key = worldNavigationKey(observation.world);
      const stairs = list(memory.navigation?.cave_links).map(link => link.caves).filter(s => s?.world_key === key && validPoint(s))
        .sort((a,b) => distance(a, observation.player) - distance(b, observation.player))[0];
      if (stairs) {
        const forage = targets.find(t => pickupActions.has(t.action) && forageFood(observation, t.product)
          && t.approach?.reachable === true && canCarry(observation, t.product));
        if (forage) return command('harvest', { target_id: String(forage.target_id) }, 'Refill the travel and fight food reserve from visible forage.', { safety: 'food' });
        if (distance(stairs, observation.player) <= 9 && list(observation.structures).some(s => s.prefab === 'cave_exit'
          && s.travel_available && distance(s, stairs) < 1)) return blocked('Back at the marked stairs. Restock food on the surface before the next deep search.');
        const reason = 'Return to the marked stairs while Wilson still has food for the trip.';
        if (canRouteTo(stairs)) return command('move_to', {x: stairs.x, z: stairs.z, native_route: true}, reason, {returning_to_stairs: true});
        const route = stationRoute(memory.navigation, observation, stairs, {failedMoves: memory.failed_moves, unsafe: (from,to) => Boolean(routeThreat(to, undefined, from))});
        return route ? command('move_to', {x: route.x, z: route.z}, reason, {returning_to_stairs: true, navigation: route})
          : blocked('Food is low and Wilson needs another land route to the marked stairs.');
      }
    }
    const need = [{ prefab: goal.prefab, amount: 1 }];
    if (observation.terrain?.overhang && list(memory.failed_moves).some(f => f.rim && distance(observation.player, f.rim) < 4)) {
      const bank = list(observation.exploration_points).filter(p => validPoint(p) && p.passable && !p.web && !p.overhang
        && !p.native_route && p.terrain_type !== 'IMPASSABLE' && distance(observation.player, p) <= 16
        && !failedLanding(p) && !routeThreat(p) && !crossesCollider(list(observation.obstacles), observation.player, p))
        .sort((a,b) => distance(b, observation.player) - distance(a, observation.player))[0];
      if (bank) return command('move_to', { x: bank.x, z: bank.z },
        'Step back onto solid ground before trying another crossing.', { deficits: need });
    }
    const previousLandmark = {monkeybarrel: 'lichen', dropperweb: 'monkeybarrel'}[goal.prefab];
    // Every reachable lichen can have a landing. Once on mud, only cross
    // toward another plant when the client actually observed a terrain gap.
    const onMud = observation.terrain?.terrain_class === 'mud' || observation.terrain?.terrain_type === 'MUD';
    const landings = list(observation.structures).filter(s => s.prefab === previousLandmark
      && (s.prefab !== 'lichen' || !onMud || ['blocked', 'water'].includes(s.approach?.reason))).map(s => s.route_landing);
    if (!onMud && goal.prefab !== 'dropperweb') landings.push(...list(observation.mud_landings));
    const crossing = landings.filter(p => canRouteTo(p) && distance(p, observation.player) > 11
      && ![...list(memory.visited), ...list(memory.navigation?.nodes)].some(old => distance(old,p) < 10))
      .sort((a,b) => distance(observation.player,a) - distance(observation.player,b))[0];
    const freshExit = () => list(observation.fog_frontiers).some(p => p.passable !== false && !p.overhang
      && /^(?:MUD|ROCKY|TRIM|BRICK|TILES)(?:_GLOW)?$/.test(p.terrain_type) && canRouteTo(p));
    const bridge = goal.prefab === 'monkeybarrel' && observation.terrain?.terrain_type === 'ROCKY' && freshExit();
    if (crossing && !bridge) return command('move_to', { x:crossing.x, z:crossing.z, native_route:true },
      'Click the revealed landing across the gap and follow the native land route.', {deficits:need});
    for (const site of list(memory.navigation?.structures).filter(s => s.prefab === goal.prefab && validPoint(s)
      && distance(s, observation.player) > 35).sort((a, b) => distance(a, observation.player) - distance(b, observation.player))) {
      // A village web on mud is a valid sighting, but a poor reason to
      // abandon an open survey once we have left the village.
      if (goal.prefab === 'dropperweb' && freshExit() && !list(memory.navigation?.coverage).some(
        p => /^BRICK(?:_GLOW)?$/.test(p.terrain_type) && p.passable !== false && !p.overhang && distance(p, site) < 6)) continue;
      const route = returnTo(site.anchor, 'Revisit the last sighting and confirm the landmark is visible.', need);
      if (route && route.status !== 'blocked') return route;
    }
    const search = explore(caveScouts[goal.prefab].search, need);
    if (search.status === 'blocked') {
      const nearby = actionableThreats(observation).find(t => isRuinsThreat(t) && validPoint(t) && distance(t, observation.player) <= 12);
      if (nearby) return combatEscape(nearby);
    }
    return search.command?.verb === 'move_to' ? opportunisticPickup(shoppingList(search), search) : search;
  }

  if (memory.hammer_drops?.length && goal.type !== 'retreat' && !hungryForPackedFood && !immediateThreat(observation)) {
    const drop = targets.filter(target => target.action === 'PICKUP' && target.approach?.reachable === true
      && memory.hammer_drops.includes(String(target.target_id))
      && canCarry(observation, target.product, target.count ?? 1, Boolean(parked)))
      .sort((a, b) => Number(b.product === 'pigskin') - Number(a.product === 'pigskin'))[0];
    if (drop) return command('harvest', { target_id: String(drop.target_id) },
      `Collect the observed ${drop.product} from the hammer worksite.`);
  }

  if (memory.dropped_gear?.length && goal.type !== 'retreat' && !hungryForPackedFood && !opponent) {
    const remainingGear = [];
    for (const gear of list(memory.dropped_gear)) {
      const gid = String(gear.target_id);
      if (items(observation).some(item => String(item.item_id) === gid)) continue;
      const ground = list(observation.targets).find(t => String(t.target_id) === gid && t.action === 'PICKUP');
      if (ground && ground.approach?.reachable === true && !failedTargets.has(gid) && !routeThreat(ground)) {
        return command('harvest', { target_id: gid }, `Recover dropped ${ground.prefab ?? gear.prefab ?? 'gear'} after combat handoff.`);
      }
      if (!ground && validPoint(gear) && validPoint(observation.player)
        && distance(observation.player, gear) <= 4 && observation.player.in_light !== false) {
        continue; // Missing on close inspection in light.
      }
      remainingGear.push(gear);
    }
    if (remainingGear.length !== list(memory.dropped_gear).length) {
      return { ...planSurvivalStep(observation, goal, { ...memory, dropped_gear: remainingGear }),
        dropped_gear_resolved: true, dropped_gear_remaining: remainingGear };
    }
  }

  if (parked && validPoint(parked)) {
    const resolved = reason => ({ ...planSurvivalStep(observation, goal, { ...memory, parked_backpack: null }),
      backpack_resolved: reason });
    if (String(observation.inventory?.equipped?.body?.item_id) === parked.target_id) return resolved('equipped');
    if (parked.combat_target && goal.type !== 'retreat' && !hungryForPackedFood && isEquipped('armorwood')) {
      const target = [...list(observation.targets), ...actionableThreats(observation), ...list(observation.mobs)].find(t =>
        String(t.target_id) === parked.combat_target && !t.dead && t.attackable === true && validPoint(t) && reachableTarget(t));
      if (target && (!atNight || workspaceLit(observation, target)) && !routeThreat(target, parked.combat_target)) {
        return engage(target, `Continue the prepared ${target.prefab} encounter before recovering the backpack.`);
      }
    }
    const { product, desired } = parked;
    if (!hungryForPackedFood && product && validPoint(parked.site) && count(observation, product) < desired) {
      // Finish the protected job and pick up its output while still armored.
      const source = targets.find(t => pigskinLandmarks.has(t.prefab) && t.action === 'HAMMER' && t.approach?.reachable === true
        && validPoint(t) && distance(t, parked.site) < 1);
      if (source && availableItem('hammer')) return workResource(source, product, desired);
      const drop = targets.find(t => t.product === product && t.action === 'PICKUP' && t.approach?.reachable === true
        && validPoint(t) && distance(t, parked.site) <= 10);
      // The suit needs an ordinary slot before the bag can reattach.
      const canStack = items(observation).some(i => i.prefab === product && i.count < i.max_stack);
      if (drop && canCarry(observation, product) && (canStack || observation.inventory.free_slots !== 1)) {
        return command('harvest', { target_id: String(drop.target_id) }, `Collect the ${product} while still protected by the log suit.`);
      }
    }
    const ground = list(observation.targets).find(t => t.prefab === 'backpack' && String(t.target_id) === parked.target_id);
    if (ground?.action === 'PICKUP' && ground.approach?.reachable === true && !failedTargets.has(parked.target_id)
      && !routeThreat(ground) && !mobileHazardOnApproach(memory.navigation, observation.player, ground)) {
      if (observation.inventory?.full && !(observation.inventory.free_slots > 0)) {
        return blocked('A free ordinary inventory slot is needed to stow the log suit when picking up the parked backpack.');
      }
      return command('harvest', { target_id: parked.target_id }, 'Pick up and re-equip the same backpack after the armor swap.');
    }
    if (!ground && Array.isArray(observation.targets) && distance(observation.player, parked) <= 4
      && observation.player.in_light !== false && observation.world?.phase !== 'night') {
      return resolved('missing_on_close_inspection');
    }
    const route = stationRoute(memory.navigation, observation, { ...parked, prefab: 'backpack' },
      { failedMoves: memory.failed_moves, unsafe: (from, to) => Boolean(routeThreat(to, undefined, from)) });
    if (route) return command('move_to', { x: route.x, z: route.z }, 'Return along observed land to recover the backpack left during the armor swap.',
      { navigation: route, ...(route.exploration ? { exploration: route.exploration } : {}) });
    return blocked('The parked backpack has no verified safe pickup or return route from here.');
  }

  // Keep collecting the spare's inputs even after the original rock or tree
  // leaves sight. Daybreak, a newly lit worksite or actual spare ends the outing.
  if (atNight && Number.isInteger(memory.work_light_materials_day) && memory.work_light_materials_day === observation.world.day && lightCount === 1 && !canCraftTorch
    && list(observation.player.skills).includes('wilson_torch_7') && !workspaceLit(observation)) return prepareWorkMaterials();

  const salvage = memory.station_salvage;
  if (memory.autumn_progression && salvage && (!atNight || workspaceLit(observation, salvage))) {
    const remaining = new Set(salvage.drops.map(drop => drop.prefab));
    const originalIds = new Set(salvage.drops.map(drop => drop.target_id));
    const incomplete = reason => ({ status: 'incomplete', x: salvage.x, z: salvage.z, remaining: [...remaining], reason });
    const retire = reason => ({ ...planSurvivalStep(observation, goal, { ...memory, station_salvage: null }),
      station_salvage_outcome: incomplete(reason) });
    if (guardSiteAt(memory.navigation, salvage) || actionableThreats(observation).some(threat =>
      avoidedMobs.has(threat.prefab) && validPoint(threat) && distance(threat, salvage) <= 10)) {
      return retire('A frog or pig guard covers the last-seen salvage. Abandon this pickup route.');
    }
    const drop = targets.filter(t => t.action === 'PICKUP' && t.approach?.reachable === true
      && remaining.has(t.product) && validPoint(t) && distance(t, salvage) <= 8 && canCarry(observation, t.product))
      .sort((a, b) => Number(originalIds.has(String(b.target_id))) - Number(originalIds.has(String(a.target_id))))[0];
    if (drop) return command('harvest', { target_id: String(drop.target_id) }, 'Recover the observed science machine salvage at its worksite.');

    if (remaining.size && distance(observation.player, salvage.lookout) > 3) {
      const route = stationRoute(memory.navigation, observation, { prefab: 'researchlab_salvage',
        ...salvage.lookout, anchor: salvage.anchor }, { failedMoves: memory.failed_moves, unsafe: (from, to) => Boolean(routeThreat(to, undefined, from)) });
      if (route) return collectNearbySupply(route) ?? command('move_to', { x: route.x, z: route.z },
        'Return along safe observed ground to inspect the temporary science machine salvage.',
        { navigation: route, ...(route.exploration ? { exploration: route.exploration } : {}) });
      return retire('No safe route or fresh scouting leg reaches the last-seen salvage.');
    }
    if (!recipes.researchlab2?.buffered && !recipes.researchlab?.buffered && recipes.researchlab?.can_build
      && ingredients('researchlab').length && failureCount('precraft', { recipe: 'researchlab' }) < 2
      && ingredients('researchlab').every(item => count(observation, item.prefab) >= item.amount + reserveAmount(item.prefab))) {
      const plan = command('precraft', { recipe: 'researchlab' }, 'Pre-craft the replacement science machine for the next field stop.');
      return remaining.size ? { ...plan, station_salvage_outcome: incomplete('Inspected the worksite; use carried materials to replace missing salvage.') } : plan;
    }
    return retire(remaining.size ? 'Inspected the worksite; remaining salvage is absent or inaccessible.'
      : 'The recovered materials and current reserves cannot fund a usable field kit.');
  }

  let goalPlan;
  if (goal.type === 'hunt') {
    if (goal.product !== 'meat' || !Number.isInteger(goal.count) || goal.count < 1) return blocked('Hunt requires meat and a positive integer desired inventory count.');
    if (count(observation, 'meat') >= goal.count) return { status: 'succeeded', reason: `Inventory contains ${count(observation, 'meat')} meat from observed pickups.` };
    goalPlan = () => obtain('meat', goal.count);
  } else if (goal.type === 'explore') {
    if (observation.world?.shard !== 'surface') return blocked('Surface exploration requires the surface shard.');
    const surveyed = list(memory.navigation?.surveyed).length;
    if (surveyed >= goal.regions) return { status: 'succeeded', reason: `Wilson has walked through ${surveyed} distinct surface regions.` };
    goalPlan = () => explore(`Explore fresh surface ground (${surveyed} of ${goal.regions} regions walked).`);
  } else if (goal.type === 'find_poi') {
    const configuredWatch = Array.isArray(memory.poi_watch) ? memory.poi_watch : [];
    const observedWatch = Array.isArray(observation.poi_watch) ? observation.poi_watch : null;
    const watchedList = [...new Set([...configuredWatch, ...(observedWatch ?? [])])];
    const explicitCustom = Array.isArray(memory.poi_watch_custom) ? memory.poi_watch_custom : [];
    const spec = resolveFindPoiSpec(observation.world?.shard, goal.target, watchedList, explicitCustom);
    if (!spec) return blocked(`Unsupported find_poi target ${JSON.stringify(goal.target)} for shard ${observation.world?.shard ?? 'unknown'}. Call dst_watch_pois to add custom prefabs dynamically.`);
    const adapterSupportsWatch = Array.isArray(observation.adapter?.capabilities)
      ? observation.adapter.capabilities.includes('poi_watch')
      : null;
    if (spec.requiresWatch && adapterSupportsWatch === false) {
      return blocked(`Target ${goal.target} requires mod adapter poi_watch support (>= 0.19.68). Run npm run install:mod and restart DST.`);
    }
    if (spec.requiresWatch && (adapterSupportsWatch === true || observedWatch !== null) && spec.prefabs?.length
      && spec.prefabs.some(p => !(observedWatch ?? []).includes(p))) {
      return waiting(`Waiting for client mod to acknowledge updated poi_watch for ${goal.target}.`);
    }
    const seenEntity = spec.prefabs?.length
      ? [...list(observation.structures), ...list(observation.targets), ...list(observation.mobs), ...list(observation.watched_pois)]
          .find(e => validPoint(e) && spec.prefabs.includes(e.prefab))
      : null;
    if (seenEntity) {
      return {
        status: 'succeeded',
        reason: `Observed ${seenEntity.prefab} at (${Math.round(seenEntity.x)}, ${Math.round(seenEntity.z)}).`,
        ...(spec.confirmedLabyrinth ? {
          labyrinth_contact: { confirmed: true, source: seenEntity.prefab, x: seenEntity.x, z: seenEntity.z, ready_for_labyrinth_task: true },
          next_goal_hint: { type: 'labyrinth' },
        } : {}),
      };
    }
    if (spec.confirmedLabyrinth) {
      const contact = confirmedLabyrinthContact(observation, memory.navigation);
      if (contact) {
        return {
          status: 'succeeded',
          reason: `Confirmed Labyrinth contact (${contact.source}) at (${Math.round(contact.x)}, ${Math.round(contact.z)}).`,
          labyrinth_contact: contact,
          next_goal_hint: { type: 'labyrinth' },
        };
      }
    }
    const seenTerrain = spec.terrainTypes?.length
      ? [observation.terrain, ...list(observation.map_samples)]
          .find(s => validPoint(s) && s.passable !== false && spec.terrainTypes.includes(s.terrain_type))
      : null;
    if (seenTerrain) {
      return { status: 'succeeded', reason: `Observed ${spec.channel} terrain (${seenTerrain.terrain_type}) at (${Math.round(seenTerrain.x)}, ${Math.round(seenTerrain.z)}).` };
    }
    const searchLabel = spec.channel ?? spec.prefabs[0];
    goalPlan = () => explore(`Search for ${searchLabel} using MapUNet fog-of-war predictions.`, [{ prefab: searchLabel, amount: 1 }]);
  } else if (goal.type === 'provision') {
    const carried = carriedFoodHunger(observation);
    if (carried >= goal.hunger) return { status: 'succeeded', reason: `Carried food supplies ${Math.floor(carried)} hunger.` };
    goalPlan = () => collectFood(`Stock food for the expedition (${Math.floor(carried)} of ${goal.hunger} hunger packed).`, true, null, goal.hunger);
  } else if (goal.type === 'gather') {
    if (typeof goal.product !== 'string' || !Number.isInteger(goal.count) || goal.count < 1) return blocked('Gather requires a product and a positive integer count.');
    if (count(observation, goal.product) >= goal.count) {
      const done = { status: 'succeeded', reason: `Inventory contains ${count(observation, goal.product)} ${goal.product}.` };
      return memory.mole_bait ? shortHunt() ?? baitAtWork(done) : done;
    }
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
      // A planned trip stays at the station through inventory confirmation
      // of its funded prototypes, even if a gather milestone separates them.
      // Lost supplies or an interrupted visit go back through the normal plan.
      for (const pending of list(memory.crafting_trip)) {
        const r = recipes[pending.recipe];
        if (!r?.can_build || r.structure || count(observation, r.product ?? pending.recipe) >= pending.count
          || !structuresIn(observation).some(s => prototypers[s.prefab] >= r.technology?.SCIENCE
            && distance(s, observation.player) <= 4)
          || !ingredients(pending.recipe).every(i => count(observation, i.prefab) >= i.amount + reserveAmount(i.prefab))) continue;
        const follow = build(pending.recipe, pending.count);
        if (follow?.command) return { ...follow, crafting_trip: { goals: memory.crafting_trip, missing: [] } };
      }
      return { status: 'succeeded', reason: recipe?.structure ? `${product} has been observed built.` : `Inventory contains ${count(observation, product)} ${product}.` };
    }
    if (name === 'backpack') {
      const pickup = pickupBackpack(desired);
      if (pickup) return pickup;
    }
    goalPlan = () => build(name, desired);
  } else if (goal.type === 'science_and_backpack') {
    const machine = structures.some(structure => prototypers[structure.prefab]) || recipes.researchlab?.buffered || recipes.researchlab2?.buffered;
    const backpack = availableItem('backpack');
    if (machine && backpack && isEquipped('backpack')) return { status: 'succeeded', reason: 'Science is available from a placed or buffered station and the backpack is equipped.' };
    const pickup = pickupBackpack();
    if (pickup) return pickup;
    goalPlan = () => {
      if (!machine || !backpack && recipes.researchlab?.buffered && !structures.some(s => prototypers[s.prefab]))
        return build('researchlab');
      if (!backpack) return build('backpack');
      return command('equip', { item_id: String(backpack.item_id) }, 'Equip the backpack to complete the goal.');
    };
  } else if (goal.type === 'recover') {
    goalPlan = () => {
      if (observation.world?.shard === 'caves') {
        const caveForage = caveSupply('blue_cap', false, 24)
          ?? caveSupply('carrot', false, 24)
          ?? caveSupply('cave_banana', false, 24)
          ?? caveSupply('cutlichen', false, 24);
        if (caveForage) return collectCaveSupply(caveForage, `Collect observed ${caveForage.product} for cave health recovery.`);
        const route = returnToResource(target => target.products.some(p => ['blue_cap', 'carrot', 'cave_banana', 'cutlichen'].includes(p)),
          'cave healing food', [{ prefab: 'blue_cap', amount: 1 }]);
        return route ?? explore('Look for open blue caps or cave healing food.', [{ prefab: 'blue_cap', amount: 1 }]);
      }
      const healingDrop = targets.find(target => pickupActions.has(target.action)
        && ['butterflywings', 'butter'].includes(target.product));
      if (healingDrop) return command('harvest', { target_id: String(healingDrop.target_id) }, 'Collect observed butterfly food for health recovery.');
      if (observation.world?.phase !== 'day') return waiting('Maintain food and light overnight; resume butterfly hunting in daylight.');
      // The native butterfly attack rejects targets beyond eight units.
      // Approach a sampled landing once, then reacquire from a fresh frame.
      for (const target of targets) {
        if (target.prefab !== 'butterfly' || !target.target_id || !validPoint(target)
          || !availablePrey(observation, memory, target)) continue;
        const id = String(target.target_id);
        if (distance(observation.player, target) <= opportunisticRadius) {
          const weapon = availableWorkTool('axe') ?? availableItem('spear') ?? availableWorkTool('pickaxe') ?? availableItem('hambat');
          if (!weapon) return build('axe');
          if (!isEquipped(weapon.prefab)) return command('equip', { item_id: String(weapon.item_id) }, `Equip ${weapon.prefab} for an ordinary butterfly hunt.`);
          return command('attack', { target_id: id }, 'Hunt the observed butterfly for natural healing drops.', { opportunistic_hunt: true });
        }
        if (list(memory.butterfly_approaches).includes(id)) continue;
        const landing = list(observation.map_samples).filter(p => p.passable && !p.web && distance(p, target) <= 4
          && canRouteTo(p) && !routeThreat(p)).sort((a, b) => distance(a, target) - distance(b, target))[0];
        if (landing) return command('move_to', { x: landing.x, z: landing.z, native_route: true },
          'Approach the butterfly on visible ground before checking its range again.', { butterfly_approach: id });
      }
      const route = returnToResource(target => target.products.some(product => ['butterflywings', 'butter'].includes(product)),
        'butterfly food', [{ prefab: 'butterflywings', amount: 1 }]);
      return route ?? explore('Look for butterflies or healing food during daylight.', []);
    };
  } else if (goal.type === 'scout' && goal.prefab === 'cave_entrance') {
    if (observation.world?.shard === 'caves') return blocked('Plugged sinkholes can be scouted on the surface.');
    const mine = targets.find(t => t.prefab === 'cave_entrance' && t.action === 'MINE' && t.target_id && validPoint(t));
    if (mine) return { status: 'succeeded', reason: 'A plugged sinkhole is visible with a native mining action.',
      target: { target_id: String(mine.target_id), prefab: mine.prefab, x: mine.x, z: mine.z } };
    goalPlan = () => {
      if (!availableWorkTool('pickaxe')) return build('pickaxe');
      const need = [{ prefab: 'cave_entrance', amount: 1 }];
      const route = scoutWorkLandmark('a mineable plug', need, [], false, site => site.prefab === 'cave_entrance'
        && !list(observation.structures).some(s => s.prefab === 'cave_entrance_open' && distance(s, site) < 2));
      return route ?? explore('Look for a plugged sinkhole along revealed ground.', need);
    };
  } else if (goal.type === 'scout') {
    if (goal.prefab !== 'spider') return blocked('Choose an ordinary spider or a plugged sinkhole to scout.');
    const target = [...actionableThreats(observation), ...observedTargets].find(entity => entity.prefab === 'spider'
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
          || routeThreat(destination)) continue;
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
      if (!hasPortableLight(observation) && !placedLight) {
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
      // Fill stock only from sources already within a short work radius. Never
      // call obtain here: a stock order alone cannot start a resource search.
      for (const target of targets) {
        if (target.distance > opportunisticRadius || !Number.isFinite(target.distance)) continue;
        if (atNight && !(workspaceLit(observation, target) || holdingLight && pickupActions.has(target.action))) continue;
        if (!pickupActions.has(target.action) && !(['DIG', 'CHOP', 'MINE'].includes(target.action)
          && availableWorkTool(target.required_tool ?? toolForAction[target.action]))) continue;
        const quantity = target.action === 'DIG' && mushroomProducts[target.prefab] ? 2 : target.count ?? 1;
        const product = [target.product, ...list(target.products)].find(name => name && canCarry(observation, name, quantity, true)
          && belowStandingLimit(memory.standing_orders, name, count(observation, name), quantity));
        if (!product) continue;
        if (workActions.has(target.action)) return workResource(target, product, count(observation, product) + 1);
        return command('harvest', { target_id: String(target.target_id) }, `Collect nearby ${product} for the standing order.`);
      }
      return waiting(`Food and light are maintained; no useful nearby work remains before daylight on day ${until}.`);
    };
  }

  // A pickaxe opens flint and gold deposits. Fund it before an optional axe
  // once the first light is ready or its ingredients can be kept in reserve.
  const phase = observation.world?.phase;
  const readyLight = healthyLight(observation);
  const pickaxeCost = ingredients('pickaxe');
  if ((preparingMachineAndPack || firstPickaxe) && !atNight && !availableWorkTool('pickaxe')
    && recipes.pickaxe?.supported !== false && pickaxeCost.length && canCarry(observation, 'pickaxe')
    && (readyLight || phase === 'day' && canCraftTorch)) {
    const needed = new Map();
    for (const ingredient of [...pickaxeCost, ...(readyLight ? [] : ingredients('torch'))]) {
      needed.set(ingredient.prefab, (needed.get(ingredient.prefab) ?? 0) + ingredient.amount);
    }
    const missing = [...needed].filter(([prefab, amount]) => count(observation, prefab) < amount);
    if (!missing.length && recipes.pickaxe.can_build) {
      return command('craft', { recipe: 'pickaxe' },
        'Make the first pickaxe while keeping the first light funded.');
    }
    if (observation.world?.shard === 'surface' && missing.length === 1 && missing[0][0] === 'flint'
      && (readyLight || observation.world.time_to_night > 45)) {
      const flint = obtain('flint', missing[0][1], ['recipe:pickaxe']);
      if (flint?.command) return flint;
    }
  }
  // Pick the starting biome's loose twigs and saplings when they are in
  // reach. A distant grass search can otherwise walk straight out of them.
  if (observation.world?.shard === 'surface' && observation.world.day === 1 && !atNight
    && (preparingMachineAndPack || firstPickaxe || goal.type === 'explore' || goal.type === 'gather' && goal.product === 'twigs')
    && count(observation, 'twigs') < (lightCount ? 4 : 6)) {
    const twig = targets.find(t => pickupActions.has(t.action) && t.product === 'twigs' && canCarry(observation, 'twigs'));
    if (twig) return command('harvest', { target_id: String(twig.target_id) }, 'Collect starting twigs for the torch and field tools.');
    const tree = targets.find(t => t.prefab === 'twiggytree' && t.action === 'CHOP' && t.approach?.reachable === true);
    if (tree && count(observation, 'twigs') < 2 && !availableWorkTool('axe') && count(observation, 'flint') === 0) {
      const flint = targets.find(t => pickupActions.has(t.action) && t.product === 'flint' && canCarry(observation, 'flint'));
      if (flint) return command('harvest', { target_id: String(flint.target_id) }, 'Collect loose flint beside the twiggy trees for the first axe.');
    }
  }
  let reservePlan;
  if (!atNight) {
    if (!recipes.torch && !hasPortableLight(observation)) return blocked('The client has not supplied the torch recipe needed for survival planning.');
    for (const ingredient of reserve) {
      const plan = obtain(ingredient.prefab, ingredient.amount, [], true);
      const torchIngredient = ingredients('torch').find(item => item.prefab === ingredient.prefab);
      const lightPreparation = !healthyLight(observation) && !placedLight && torchIngredient
        && count(observation, ingredient.prefab) < torchIngredient.amount;
      if (plan) {
        const preparation = { ...plan, reason: `Reserve ${preparingMachineAndPack ? 'light and backpack' : 'torch'} materials. ${plan.reason}`,
          preparing: preparingMachineAndPack ? 'science_and_backpack' : 'torch', ...(lightPreparation ? { safety: 'light' } : {}) };
        if (lightPreparation) return preparation.command?.verb === 'move_to'
          ? opportunisticPickup(shoppingList(), preparation) : preparation;
        if (!canCarry(observation, ingredient.prefab)) continue;
        reservePlan ??= preparation;
      }
    }
    if (observation.world?.phase === 'dusk' && !lightCount && !placedLight
      && ingredients('torch').length && ingredients('torch').every(ingredient => count(observation, ingredient.prefab) >= ingredient.amount)) {
      return { ...build('torch', count(observation, 'torch') + 1, [], true),
        reason: 'Prepare one night torch and keep it stowed until actual night.', safety: 'light' };
    }
  }
  const normalPlan = goalPlan() ?? blocked('The goal has no executable next step; inspect the observation.');
  if (passing && normalPlan.command?.verb === 'move_to') return normalPlan;
  if (memory.shopping_waypoint && !reservePlan && !normalPlan.safety
    && ['harvest', 'work'].includes(normalPlan.command?.verb)
    && targets.some(t => String(t.target_id) === normalPlan.command.args.target_id
      && (goal.product === t.product || list(t.products).includes(goal.product)))) {
    return shortHunt() ?? normalPlan;
  }
  const readyCraft = !normalPlan.safety && ['craft', 'precraft'].includes(normalPlan.command?.verb);
  if (!readyCraft && goal.type !== 'recover' && normalPlan.safety !== 'light') {
    const pickup = collectNearbySupply(normalPlan.command?.verb === 'move_to' ? normalPlan.command.args : undefined);
    if (pickup && !(normalPlan.command?.verb === pickup.command?.verb
      && normalPlan.command?.args.target_id === pickup.command?.args.target_id)) return shortHunt() ?? baitAtWork(pickup);
  }
  const reserveTarget = reservePlan?.command?.verb === 'harvest'
    ? targets.find(target => String(target.target_id) === reservePlan.command.args.target_id) : null;
  const nearbyReserve = reserveTarget && reserveTarget.distance <= opportunisticRadius;
  // Optional reserves may be collected nearby, but must not redirect an
  // executable goal onto a distant resource return (or long harvest approach).
  // The first immediately craftable light was handled above independently.
  const preferredPlan = reservePlan && (nearbyReserve || !normalPlan.command) ? reservePlan : normalPlan;
  if (goal.type==='travel' && !preferredPlan.safety && preferredPlan.command?.verb==='move_to') return shortHunt() ?? baitAtWork(preferredPlan);
  if (['travel', 'recover'].includes(goal.type)) return preferredPlan;
  if (readyCraft && normalPlan.crafting_trip) return normalPlan;
  // Choose a food outing before setting up optional work lighting. Otherwise a
  // toss can alternate with food-driven departure and immediate torch recovery.
  // Immediate darkness/low-fuel protection has already run above, and food's
  // own command still equips carried light before leaving a stationary source.
  const foodHunger = carriedFoodHunger(observation);
  if (foodHunger < foodReserveHunger) {
    const hunger = observation.player.hunger?.current;
    const needsOutingFood = !caveExpedition && !hasCaveFallbackRations && Number.isFinite(hunger) && hunger + foodHunger <= 90;
    const food = collectFood(`Replenish the food reserve (${foodHunger.toFixed(1)} of ${foodReserveHunger} hunger carried).`, needsOutingFood, preferredPlan);
    if (food && !(food === preferredPlan && preferredPlan.needs_portable_light && placedLight))
      return baitAtWork(beforeDeparture(foodOuting(food)));
  }
  if (readyCraft || (normalPlan.safety === 'light' && !normalPlan.before_move)) return normalPlan;
  if (goal.type === 'scout') return preferredPlan;
  const hunt = !['hunt', 'recover'].includes(goal.type) && shortHunt();
  if (hunt) return hunt;
  const wanted = shoppingList(normalPlan);
  const pickup = opportunisticPickup(wanted, preferredPlan);
  return baitAtWork(beforeDeparture(pickup === preferredPlan ? opportunisticWork(wanted, preferredPlan) : pickup));
}
