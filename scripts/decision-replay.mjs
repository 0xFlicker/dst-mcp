// Offline, one decision per objective per historical pause. The first sample
// of a pause is the entire input. We do not apply any proposed action to DST.
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import orders from '../config/guardian-opening.json' with { type: 'json' };
import { createNavigation, observeNavigation } from '../src/navigation.mjs';
import { products } from '../src/orders.mjs';
import { createSurvivalMemory, planSurvival, workspaceLit } from '../src/survival.mjs';
import { analyzeTrace } from './behavior-runner.mjs';

const provision = { type: 'provision', hunger: 150 };
const objectives = {
  surface: {
    science: { type: 'science_and_backpack' }, provisions: provision,
    alchemy: { type: 'craft', recipe: 'researchlab2', count: 1 },
    grass: { type: 'gather', product: 'cutgrass', count: 15 },
    entrance: { type: 'scout', prefab: 'cave_entrance' },
  },
  caves: {
    provisions: provision, bulbs: { type: 'gather', product: 'lightbulb', count: 20 },
    lichen: { type: 'gather', product: 'cutlichen', count: 10 },
    webs: { type: 'scout', prefab: 'dropperweb' },
  },
};
const tool = { MINE: 'pickaxe', CHOP: 'axe', DIG: 'shovel', HAMMER: 'hammer' };
const recipes = new Set(('researchlab researchlab2 backpack shovel armorwood spear hammer footballhat hambat ' +
  'pickaxe axe torch campfire lantern rope boards cutstone transistor transmute_goldnugget').split(' '));

// Count only proposals with independent evidence in this frame. Movement,
// equipment changes, combat and missing records remain unverified proposals.
export function opportunity(o, command) {
  if (!command || !o.inventory?.counts) return null;
  const { verb, args } = command, inv = o.inventory, p = o.player;
  const dark = o.world.shard === 'caves' || o.world.phase === 'night' && !(o.world.full_moon && p.in_light);
  if (verb === 'eat') {
    const food = inv.items?.find(i => i.item_id === args.item_id && i.can_eat && i.count > 0);
    return food && !p.spawn_protected && p.hunger.current < p.hunger.max && food.hunger_value > 0 ? 'eat' : null;
  }
  if (verb === 'refuel_lantern') {
    const lamp = inv.items?.find(i => i.item_id === args.item_id && i.prefab === 'lantern');
    const bulb = inv.items?.find(i => i.item_id === args.fuel_id && i.prefab === 'lightbulb' && i.count > 0);
    return bulb && Number.isFinite(lamp?.percent) && lamp.percent < 1 ? 'refuel_lantern' : null;
  }
  if (verb === 'craft') {
    const r = o.recipes?.[args.recipe];
    if (!r?.can_build || r.supported === false ||
        dark && !['torch', 'campfire', 'lantern'].includes(args.recipe) && !workspaceLit(o)) return null;
    if (!r.buffered && !(r.ingredients?.length && r.ingredients.every(i => inv.counts[i.prefab] >= i.amount))) return null;
    if (r.structure && (!r.placement || !(Math.hypot(p.x - r.placement.x, p.z - r.placement.z) <= 12)
      || args.x != null && (args.x !== r.placement.x || args.z !== r.placement.z))) return null;
    return recipes.has(args.recipe) ? 'craft_' + args.recipe : 'craft_other';
  }
  if (verb !== 'work' && verb !== 'harvest') return null;
  const target = o.targets?.find(t => t.target_id === args.target_id && t.approach?.reachable === true
    && Math.hypot(p.x - t.x, p.z - t.z) <= 35);
  if (!target) return null;
  if (verb === 'work') {
    const kind = args.action ?? target.action;
    const hands = inv.equipped?.hands?.prefab;
    if (!Object.hasOwn(tool, kind) || (target.action !== kind && !target.work_actions?.includes(kind))
      || ![tool[kind], 'golden' + tool[kind]].includes(hands) || dark && !workspaceLit(o, target)) return null;
    return 'work_' + kind.toLowerCase();
  }
  if (!['PICK', 'PICKUP'].includes(target.action)) return null;
  if (dark && !(['torch', 'lantern'].includes(inv.equipped?.hands?.prefab) && inv.equipped.hands.percent > 0)
    && !workspaceLit(o, target)) return null;
  if (!(inv.free_slots > 0 || inv.items?.some(i => i.prefab === target.product && i.location !== 'equipped'
    && i.max_stack - i.count >= (target.count ?? 1)))) return null;
  return products.includes(target.product) ? 'harvest_' + target.product : 'harvest_other';
}

export function replayDecisions({ passes = 5, ...window } = {}) {
  if (!Number.isInteger(passes) || passes < 1 || passes > 1000) throw new Error('Choose 1 to 1000 passes.');
  const goals = {}, opportunities = {}, examples = [];
  let calls = 0, plannerMs = 0, supported = 0, supportedMs = 0;
  const started = performance.now();
  const { execution } = analyzeTrace({ ...window, onIdle(o, t, ms) {
    const navigation = observeNavigation(createNavigation(), o);
    const evidence = new Set();
    for (const [name, goal] of Object.entries(objectives[o.world.shard])) {
      const row = goals[o.world.shard + '/' + name] ??= { windows: 0, evidence_s: 0, proposals: {}, evidence: {} };
      row.windows++;
      let first;
      for (let i = 0; i < passes; i++) {
        const begin = performance.now();
        const memory = createSurvivalMemory(o, goal, navigation, orders);
        memory.observed_at = t;
        const plan = planSurvival(o, goal, memory);
        plannerMs += performance.now() - begin;
        calls++;
        if (!i) first = plan;
        else if (plan.status !== first.status || JSON.stringify(plan.command) !== JSON.stringify(first.command))
          throw new Error('Planner decision varied across repetitions of one frame.');
      }
      const label = first.command?.verb ?? first.status;
      row.proposals[label] = (row.proposals[label] ?? 0) + 1;
      const action = opportunity(o, first.command);
      if (action) {
        row.evidence[action] = (row.evidence[action] ?? 0) + 1;
        row.evidence_s += ms;
        evidence.add(action);
      }
    }
    if (evidence.size) {
      supported++;
      supportedMs += ms;
      for (const action of evidence) {
        const row = opportunities[action] ??= { windows: 0, window_s: 0 };
        row.windows++;
        row.window_s += ms;
      }
      examples.push({ at: new Date(t).toISOString(), day: o.world.day, shard: o.world.shard,
        seconds: ms / 1000, proposals: [...evidence] });
      examples.sort((a, b) => b.seconds - a.seconds);
      if (examples.length > 8) examples.pop();
    }
  } });
  for (const row of Object.values(goals)) row.evidence_s /= 1000;
  for (const row of Object.values(opportunities)) row.window_s /= 1000;
  return { scope: 'Independent first-frame proposals. No transitions, receipts or measured time savings.',
    window: execution.window, living_samples: execution.living_samples, observed_s: execution.observed_s,
    idle_windows_over_5s: execution.idle_over_5s, supported_windows: supported, supported_window_s: supportedMs / 1000,
    timing: { passes, calls, planner_ms: plannerMs, decisions_per_s: calls ? calls * 1000 / plannerMs : null,
      including_trace_ms: performance.now() - started },
    opportunities, goals, examples };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const { values } = parseArgs({ options: {
    trace: { type: 'string' }, from: { type: 'string' }, to: { type: 'string' }, offset: { type: 'string' },
    passes: { type: 'string' }, help: { type: 'boolean' },
  } });
  if (values.help) {
    console.log(`node scripts/decision-replay.mjs --from 2026-12-02T06:41:00Z --to 2026-12-02T06:43:00Z
    [--trace .local/bridge/trace.jsonl] [--offset BYTE] [--passes 5]

Each objective uses only the first client frame of each clear pause >5 s.
Standing orders and source permissions come from config/guardian-opening.json.
Planner throughput includes fresh goal memory and excludes trace parsing,
single-frame navigation, and checks. Repetitions count only toward throughput.
An observed recipe, pickup, work tool, fuel or meal supports a proposal. Durations
cover historical pauses, overlap across goals and are deduplicated in the total.
No game actions are performed. No saved route or prior task memory is used.`);
  } else {
    const result = replayDecisions({ ...values, offset: Number(values.offset ?? 0), passes: Number(values.passes ?? 5) });
    console.log(JSON.stringify(result, null, 2));
  }
}
