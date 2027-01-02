// Offline analysis of the append-only bridge trace. Only export derived values.
// Never persist entire observations, user names, server IDs, arguments or errors.
import { closeSync, existsSync, fstatSync, openSync, readFileSync, readSync, writeFileSync, writeSync } from 'node:fs';
import { join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { localRoot } from './paths.mjs';
import { expeditionStock } from './expedition-stock.mjs';

const block = 1024 * 1024;
const tiers = ['historical', 'train', 'validation', 'locked', 'live'];
const verbs = new Set(('join select_character stop move_to follow_cave_edge harvest open_tumbleweed wormhole_travel work craft ' +
  'precraft equip unequip beard_transfer eat attack toss_torch ignite cave_travel drop_light drop_item cook_meatballs ' +
  'cook_meat cook_green_cap cook_blue_cap refuel_lantern feed_beefalo play_pan_flute loot_container ' +
  'log_decision set_interests native_rl').split(' '));
const supplies = ('cutgrass twigs log flint rocks goldnugget pigskin meat cookedmeat lightbulb carrot berries cutlichen ' +
  'blue_cap blue_cap_cooked green_cap green_cap_cooked nightmarefuel wormlight wormlight_lesser mole molehat panflute ' +
  'minotaurhorn yellowstaff yellowamulet ruins_bat ruinshat armorruins thulecite').split(' ');
const kit = 'pickaxe axe torch hammer backpack armorwood spear pigskin meat footballhat hambat lantern molehat yellowamulet yellowstaff ruins_bat ruinshat armorruins minotaurhorn panflute'.split(' ');
const opportunisticPrefabs = ['yellowamulet', 'ruins_bat', 'ruinshat', 'armorruins', 'molehat', 'orangestaff'];
const ruinsStructures = new Set([
  'ancient_altar', 'ancient_altar_broken', 'nightmarelight', 'nightmarefissure',
  'ruins_statue_head', 'ruins_statue_mage',
]);
const ruinsMobs = new Set(['bishop_nightmare', 'knight_nightmare', 'rook_nightmare', 'ruinsnightmare']);
const lootAllowlist = new Set([
  'yellowstaff', 'ruinshat', 'armorruins', 'yellowamulet', 'ruins_bat', 'minotaurhorn',
  'orangestaff', 'orangeamulet', 'greenstaff', 'atrium_key', 'thulecite', 'thulecite_pieces',
  'redgem', 'bluegem', 'purplegem', 'greengem', 'yellowgem', 'orangegem',
  'support_pillar_scaffold_blueprint', 'chesspiece_minotaur_sketch',
]);
const seconds = ms => ms / 1000;
const utc = t => new Date(t).toISOString();
const verbOf = action => verbs.has(action?.verb) ? action.verb : 'unknown';

export function resolveTracePath({ trace, bridgeDir = join(localRoot, 'bridge') } = {}) {
  if (trace) return trace;
  const dir = resolve(bridgeDir);
  const pointer = join(dir, 'trace.latest.json');
  if (existsSync(pointer)) {
    const meta = JSON.parse(readFileSync(pointer, 'utf8'));
    if (typeof meta?.path === 'string' && meta.path && existsSync(meta.path)) return meta.path;
    const rel = typeof meta?.relative_path === 'string' ? meta.relative_path
      : (typeof meta?.trace === 'string' ? meta.trace : null);
    if (rel) {
      const candidate = resolve(dir, rel);
      if (candidate === dir || candidate.startsWith(dir + sep)) {
        if (existsSync(candidate)) return candidate;
      }
    }
  }
  return join(dir, 'trace.jsonl');
}

function timestamp(value) {
  const t = Date.parse(value);
  if (!Number.isFinite(t) || !/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,3})?Z$/.test(value))
    throw new Error('Use UTC timestamps such as 2026-12-02T14:33:26Z.');
  return t;
}

function decode(bytes, offset) {
  try {
    const event = JSON.parse(bytes);
    return { event, offset, t: timestamp(event.at) };
  } catch {
    // V8's JSON error can include the raw event.
    throw new Error(`Invalid trace JSON or UTC time at byte ${offset}.`);
  }
}

// Accept offsets above 4 GiB and mid-record seeks. Keep a bounded read buffer
// plus only the current incomplete line, even with multibyte names in the log.
function* records(fd, start, end) {
  let pos = start ? start - 1 : 0, skip = start > 0, tail = Buffer.alloc(0);
  while (pos < end) {
    const size = Math.min(block, end - pos);
    const bytes = Buffer.allocUnsafe(tail.length + size);
    tail.copy(bytes);
    const offset = pos - tail.length;
    const read = readSync(fd, bytes, tail.length, size, pos);
    if (read !== size) throw new Error('Trace changed during analysis.');
    pos += read;
    let i = 0;
    for (let j; (j = bytes.indexOf(10, i)) >= 0; i = j + 1) {
      if (!skip) yield decode(bytes.subarray(i, j), offset + i);
      skip = false;
    }
    tail = bytes.subarray(i);
  }
  if (tail.length && !skip) yield decode(tail, end - tail.length);
}

// Trace timestamps are assigned in append order by src/server.mjs. Find a
// lower bound, then scan through any equal timestamps at the window edge.
function seek(fd, size, from) {
  let lo = 0, hi = size;
  while (hi - lo > block) {
    const mid = Math.floor((lo + hi) / 2);
    const row = records(fd, mid, size).next().value;
    if (row && row.t < from) lo = row.offset;
    else hi = mid;
  }
  return lo;
}

function activity(o, verb) {
  const p = o.player, c = o.local_control;
  if (c?.passage?.defense_owns_movement || c?.encounter?.active || o.native_rl?.active) return 'defense';
  if (verb) return 'command';
  if (p.busy || p.attacking || p.working) return 'busy';
  if (p.moving) return 'moving';
  return p.in_light && p.controls_enabled && !p.spawn_protected && !c?.paused && !o.threats?.length ? 'idle' : 'unclear';
}

function stock(o, prefab) {
  return (o.inventory?.counts?.[prefab] ?? 0) + (o.inventory?.beard?.counts?.[prefab] ?? 0);
}

function sightings(o, guardian) {
  const result = kit.filter(name => o.inventory?.counts && stock(o, name) > 0);
  const seen = new Set(o.structures?.map(x => x.prefab));
  for (const name of ['researchlab', 'researchlab2', 'cave_entrance', 'cave_entrance_open', 'lichen', 'monkeybarrel', 'dropperweb']) {
    if (seen.has(name)) result.push('seen_' + name);
  }
  if (o.world.shard === 'caves') {
    result.push('underground');
    if (/^BRICK(?:_GLOW)?$/.test(o.terrain?.terrain_type)) result.push('brick_footing');
    if (guardian) result.push('seen_minotaur');
    if (guardian?.guardian_approach === true) result.push('living_guardian');
  }
  return result;
}

function sample(o, t, command) {
  const p = o.player, w = o.world, verb = command ? verbOf(command) : null;
  // A deliberate allowlist shared with the local recording viewer.
  return { t, x: p.x, z: p.z, day: w.day, shard: w.shard,
    hp: p.health.current, hunger: p.hunger.current, sanity: p.sanity.current, verb, mode: activity(o, verb) };
}

// Preserve the difference between a search and a directed route without
// serializing task payloads, account identifiers or command arguments.
function routeOrder(t, goal) {
  if (goal?.type === 'travel' && Array.isArray(goal.waypoints))
    return { t, type: 'travel', count: goal.waypoints.length };
  if (goal?.type !== 'labyrinth') return;
  if (goal.x === undefined && goal.z === undefined) return { t, type: 'maze' };
  if (Number.isFinite(goal.x) && Number.isFinite(goal.z)) return { t, type: 'lane', x: goal.x, z: goal.z };
}

// Only link pickups to drops from the same demolition in this client
// session. Keep entity identities local, never in the exported frames.
function scienceReceipt(t, command, action, drops) {
  const r = action.result, args = command.args;
  if (action.status !== 'succeeded' || command.verb !== action.verb || !r || !args) return;
  if (action.verb === 'work' && r.action === 'HAMMER' && r.depleted === true
    && r.target_id && args.target_id === r.target_id && Array.isArray(r.drops)) {
    const materials = ['pigskin','boards','cutstone'];
    const batch = new Map(r.drops.filter(d => d?.target_id && materials.includes(d.prefab))
      .map(d => [d.target_id,d.prefab]));
    if (new Set(batch.values()).size !== materials.length) return;
    for (const [id,product] of batch) drops.set(id,product);
    return { t, type:'salvage' };
  }
  if (action.verb === 'harvest' && r.product && drops.get(args.target_id) === r.product
    && Number.isInteger(r.gained) && r.gained > 0 && Number.isInteger(r.count) && r.count >= r.gained) {
    drops.delete(args.target_id);
    return { t, type:'pickup', product:r.product, count:r.count };
  }
  if (args.recipe !== r.recipe || r.recipe !== r.product) return;
  if (action.verb === 'precraft' && r.buffered === true && r.recipe === 'researchlab')
    return { t, type:'buffer' };
  if (action.verb !== 'craft') return;
  if (['researchlab','researchlab2'].includes(r.recipe) && r.built === true ||
    ['backpack','rope','shovel','spear','transistor','footballhat','hambat'].includes(r.recipe)
      && Number.isInteger(r.gained) && r.gained > 0) return { t, type:'craft', product:r.recipe };
}

function isSurfaceReady(o) {
  if (!o.inventory?.counts) return false;
  const hasWeapon = stock(o, 'hambat') > 0 || stock(o, 'spear') > 0;
  const hasArmor = stock(o, 'footballhat') > 0 || stock(o, 'armorwood') > 0;
  const hasLight = stock(o, 'lantern') > 0 || stock(o, 'torch') > 0;
  const hasTools = (stock(o, 'pickaxe') > 0 || stock(o, 'goldenpickaxe') > 0)
    && (stock(o, 'axe') > 0 || stock(o, 'goldenaxe') > 0);
  return hasWeapon && hasArmor && hasLight && hasTools;
}

function isDarkEnvironment(o) {
  if (o.world?.shard === 'caves') return true;
  return o.world?.phase === 'night' && !(o.world?.full_moon === true && o.player?.in_light === true);
}

function sanitizeProgression(progressionState) {
  if (!progressionState || typeof progressionState !== 'object') return null;
  const cur = progressionState.current_attempt;
  return {
    uninterrupted_valid: progressionState.uninterrupted_valid !== false,
    rollbacks: Number.isInteger(progressionState.rollbacks) ? progressionState.rollbacks : 0,
    attempt_number: Number.isInteger(cur?.attempt_number) ? cur.attempt_number : 1,
    is_restored: cur?.is_restored === true,
    classification: cur?.is_restored === true || progressionState.uninterrupted_valid === false
      ? 'assisted_retry' : 'uninterrupted',
    parent_checkpoint: typeof cur?.parent_checkpoint === 'string' ? cur.parent_checkpoint : null,
  };
}

function summarize(rows, tier, replay, onIdle, onSample, { progressionState = null, dayCap = 15 } = {}) {
  const execution = { tier, observations: 0, living_samples: 0, invalid_samples: 0, sessions: 0,
    commands: 0, receipts: 0, succeeded: 0, failed: 0, cancelled: 0, by_verb: {},
    manual_takeover_sessions: 0, ghost_sessions: 0, gaps: 0, prediction_on_samples: 0,
    observed_s: 0, clear_idle_s: 0, idle_outside_tasks_s: 0, idle_over_5s: 0, excess_over_5s: 0, longest_idle: [] };
  const maps = new Map(), flow = new Map(), milestones = [], scorecard = [];
  let previous, dayRow, idle, segment, command, task, play, session;
  let lastDay = null, lastClock = null, lastShard = null;
  let inFoodCrisis = false, inLightCrisis = false;
  let sawFirstGold = false, rlPolicyWasActive = false;
  const orders = [];
  const drops = new Map();
  const expMilestones = {
    surface_ready: null,
    cave_entry_committed: null,
    ruins_entered: null,
    labyrinth_accessed: null,
    ag_contact: null,
    ag_engaged: null,
    ag_killed: null,
    horn_picked_up: null,
    minotaurchest_looted: null,
    yellowstaff_obtained: null,
  };
  const opportunisticCrafts = Object.fromEntries(opportunisticPrefabs.map(p => [p, null]));
  const expMetrics = {
    first_gold_day: null,
    gold_delay_s: 0,
    food_crisis_events: 0,
    food_crisis_s: 0,
    light_crisis_events: 0,
    light_crisis_s: 0,
    damage_taken: 0,
    hits_taken: 0,
    stalls: 0,
    stall_failures: 0,
    interventions: 0,
    stop_commands: 0,
    decisions_logged: 0,
    decisions_dispatched: 0,
    interests_updates: 0,
    rl_policy_activations: 0,
    overlap_handoffs: 0,
    combat_handoffs: 0,
    rollbacks_detected: 0,
  };
  let dayCapAbort = { triggered: false, day: null, at: null };
  const census = a => execution.by_verb[verbOf(a)] ??= { commands: 0, succeeded: 0, failed: 0, cancelled: 0 };
  const markMilestone = (key, data) => { if (!expMilestones[key]) expMilestones[key] = data; };

  function endIdle() {
    if (!idle) return;
    if (idle.ms > 5000) {
      // Replay only the state available at the start. Duration is for
      // retrospective accounting, never an input to the planner.
      onIdle?.(idle.observation, idle.start, idle.ms);
      execution.idle_over_5s++;
      execution.excess_over_5s += idle.ms - 5000;
      execution.longest_idle.push({ at: utc(idle.start), leg: idle.leg, day: idle.day, seconds: seconds(idle.ms) });
      execution.longest_idle.sort((a, b) => b.seconds - a.seconds);
      if (execution.longest_idle.length > 10) execution.longest_idle.pop();
    }
    idle = null;
  }

  function interval(now, o) {
    const { frame: p, observation: old, managed } = previous;
    const ms = now.t - p.t;
    if (ms < 0 || ms >= 2000) {
      execution.gaps++;
      endIdle();
      return;
    }
    dayRow.observed_s += ms;
    execution.observed_s += ms;
    if (!sawFirstGold && p.shard === 'surface') expMetrics.gold_delay_s += ms;
    if (p.hunger <= 15) expMetrics.food_crisis_s += ms;
    if (isDarkEnvironment(old) && old.player?.in_light === false) expMetrics.light_crisis_s += ms;
    if (now.hp < p.hp) {
      expMetrics.damage_taken += p.hp - now.hp;
      expMetrics.hits_taken += 1;
    }
    if (p.mode === 'idle') {
      idle ??= { start: p.t, leg: dayRow.leg, day: p.day, ms: 0, observation: old };
      idle.ms += ms;
      dayRow.clear_idle_s += ms;
      execution.clear_idle_s += ms;
      if (!managed) execution.idle_outside_tasks_s += ms;
    } else endIdle();
    if (p.mode === 'defense') dayRow.defense_s += ms;
    if (p.hunger < 40) dayRow.hungry_s += ms;
    if (old.player.moving) dayRow.moving_s += ms;
    const key = [p.mode, p.verb].join('/');
    if (!flow.has(key)) flow.set(key, { activity: p.verb ?? p.mode, mode: p.mode, seconds: 0, lost: {}, gained: {} });
    const row = flow.get(key);
    row.seconds += ms;
    function change(name, delta) {
      if (!delta) return;
      const values = delta > 0 ? row.gained : row.lost;
      values[name] = (values[name] ?? 0) + Math.abs(delta);
    }
    for (const name of ['hp', 'sanity', 'hunger']) change(name, now[name] - p[name]);
    if (old.inventory?.counts && o.inventory?.counts) {
      for (const name of supplies) change(name, stock(o, name) - stock(old, name));
    }
  }

  for (const { event: r, t } of rows) {
    if (r.event === 'command') {
      command = r;
      if (r.verb === 'stop') {
        orders.push({ t, type: 'stop' });
        expMetrics.stop_commands++;
      }
      census(r).commands++;
      execution.commands++;
    } else if (r.event === 'action_result') {
      const a = r.action;
      if (!['succeeded', 'failed', 'cancelled'].includes(a.status)) throw new Error('Unknown terminal receipt status.');
      if (a.status === 'failed' && typeof a.error === 'string' && /stalled/i.test(a.error)) {
        expMetrics.stall_failures++;
      }
      if (a.status === 'succeeded' && a.verb === 'loot_container' && a.result?.prefab === 'minotaurchest') {
        const lootedPrefabs = Array.isArray(a.result.looted)
          ? a.result.looted.map(item => item?.prefab).filter(p => lootAllowlist.has(p))
          : [];
        if (expMilestones.minotaurchest_looted) {
          expMilestones.minotaurchest_looted.looted_prefabs = [
            ...new Set([...(expMilestones.minotaurchest_looted.looted_prefabs ?? []), ...lootedPrefabs]),
          ];
        } else {
          markMilestone('minotaurchest_looted', { day: lastDay, at: utc(t), looted_prefabs: lootedPrefabs });
        }
        if (lootedPrefabs.includes('yellowstaff')) {
          markMilestone('yellowstaff_obtained', { day: lastDay, at: utc(t) });
        }
      }
      if (a.id && a.id === command?.id) {
        if (a.verb === 'stop' && command.verb === 'stop') orders.push({ t, type: 'receipt', status: a.status });
        const science = scienceReceipt(t, command, a, drops);
        if (science) orders.push(science);
        command = null;
      }
      census(a)[a.status]++;
      execution[a.status]++;
      execution.receipts++;
    } else if (r.event === 'decision_logged') {
      expMetrics.decisions_logged++;
    } else if (r.event === 'decision_dispatched') {
      expMetrics.decisions_dispatched++;
    } else if (r.event === 'interests_updated') {
      expMetrics.interests_updates++;
    } else if (r.event === 'native_rl_mode') {
      const active = r.native_rl_mode?.active === true;
      if (active && !rlPolicyWasActive) {
        expMetrics.rl_policy_activations++;
        if (r.native_rl_mode?.specialist === 'ag') markMilestone('ag_engaged', { day: lastDay, at: utc(t) });
      }
      rlPolicyWasActive = active;
    } else if (r.event === 'native_rl_handoff') {
      rlPolicyWasActive = false;
      expMetrics.combat_handoffs++;
      const reason = r.receipt?.handoff_reason ?? r.receipt?.reason ?? r.receipt?.outcome;
      if (reason === 'guardian_killed' || reason === 'chest_spawned') {
        markMilestone('ag_killed', { day: lastDay, at: utc(t) });
      }
    } else if (r.event === 'task_started') {
      task = true;
      const order = routeOrder(t, r.task?.goal);
      if (order) orders.push(order);
    } else if (r.event === 'task_result') task = false;
    else if (r.event === 'play_started') play = true;
    else if (r.event === 'play_result') play = false;
    if (r.event !== 'observation') continue;
    execution.observations++;
    const o = r.observation, w = o.world, p = o.player;
    if (session?.id !== r.session || !session) {
      if (session) orders.length = 0;
      drops.clear();
      session = { id: r.session };
      if (previous && !['join', 'cave_travel'].includes(command?.verb)) command = null;
      segment = null;
      inFoodCrisis = false;
      inLightCrisis = false;
    }
    if (!session.ghost && (r.lifecycle === 'ghost' || p?.health?.current === 0)) {
      execution.ghost_sessions++;
      session.ghost = true;
      if (segment) dayRow.ghost = true;
    }
    if (r.lifecycle !== 'in_game' || session.ghost || o.observation_failed ||
        !['surface', 'caves'].includes(w?.shard) || ![w.day, p?.x, p?.z, p?.health?.current,
          p?.hunger?.current, p?.sanity?.current].every(Number.isFinite)) {
      if (r.lifecycle === 'in_game') execution.invalid_samples++;
      previous = null;
      endIdle();
      continue;
    }
    if (!session.living) {
      session.living = true;
      execution.sessions++;
    }
    if (!session.manual && /^Manual (gameplay|mouse|inventory) input took control$/.test(o.local_control?.revoked_reason)) {
      execution.manual_takeover_sessions++;
      session.manual = true;
    }
    if (p.movement_prediction) execution.prediction_on_samples++;
    const frame = sample(o, t, command ?? o.active_command);
    if (orders.length) frame.orders = orders.splice(0);
    execution.living_samples++;
    const key = w.shard + '/' + w.id;
    if (!maps.has(key)) maps.set(key, maps.size + 1);
    const clockNow = frame.day + (Number.isFinite(w.time) ? w.time : 0);
    const dayRegressed = previous && frame.day < previous.frame.day;
    const crossSessionRollback = !previous && lastDay !== null && w.shard === lastShard
      && (frame.day < lastDay || (lastClock !== null && Number.isFinite(w.time) && clockNow + 0.01 < lastClock));
    if (dayRegressed || crossSessionRollback) expMetrics.rollbacks_detected++;
    if (maps.get(key) !== segment?.map || dayRegressed) {
      previous = null;
      endIdle();
      segment = { leg: milestones.length + 1, map: maps.get(key), shard: w.shard, first_seen: {} };
      milestones.push(segment);
      dayRow = null;
    }
    if (previous) interval(frame, o);
    lastDay = frame.day;
    lastClock = clockNow;
    lastShard = w.shard;
    if (!dayRow || frame.day !== dayRow.day) {
      dayRow = { leg: segment.leg, map: segment.map, shard: w.shard, day: frame.day, start: utc(t),
        samples: 0, observed_s: 0, clear_idle_s: 0, defense_s: 0, moving_s: 0, hungry_s: 0, ghost: false };
      scorecard.push(dayRow);
    }
    dayRow.samples++;
    dayRow.end = utc(t);
    for (const stat of ['hp', 'hunger', 'sanity']) dayRow[stat] = frame[stat];

    // Track crisis transitions, gold timing, opportunistic crafts, and full AG milestones.
    const foodNow = frame.hunger <= 15;
    if (foodNow && !inFoodCrisis) expMetrics.food_crisis_events++;
    inFoodCrisis = foodNow;
    const lightNow = isDarkEnvironment(o) && p.in_light === false;
    if (lightNow && !inLightCrisis) expMetrics.light_crisis_events++;
    inLightCrisis = lightNow;
    if (!sawFirstGold && stock(o, 'goldnugget') > 0) {
      sawFirstGold = true;
      expMetrics.first_gold_day = frame.day;
    }
    if (isSurfaceReady(o)) {
      markMilestone('surface_ready', { day: frame.day, at: utc(t), stock: expeditionStock(o) });
    }
    for (const prefab of opportunisticPrefabs) {
      if (!opportunisticCrafts[prefab] && stock(o, prefab) > 0) {
        opportunisticCrafts[prefab] = { day: frame.day, at: utc(t) };
      }
    }
    if (stock(o, 'minotaurhorn') > 0) {
      markMilestone('horn_picked_up', { day: frame.day, at: utc(t) });
      markMilestone('ag_killed', { day: frame.day, at: utc(t), stock: expeditionStock(o) });
    }
    if (stock(o, 'yellowstaff') > 0) {
      markMilestone('yellowstaff_obtained', { day: frame.day, at: utc(t) });
    }

    const guardian = w.shard === 'caves' && o.mobs?.find(m => m.prefab === 'minotaur' && m.target_id && m.dead === false);
    if (w.shard === 'caves') {
      markMilestone('cave_entry_committed', { day: frame.day, at: utc(t), stock: expeditionStock(o) });
      const seenStructs = new Set((o.structures ?? []).map(x => x.prefab));
      const inRuins = /^(TILES|TRIM)(?:_GLOW)?$/.test(o.terrain?.terrain_type)
        || [...seenStructs].some(prefab => ruinsStructures.has(prefab))
        || (o.mobs ?? []).some(m => ruinsMobs.has(m.prefab));
      if (inRuins) markMilestone('ruins_entered', { day: frame.day, at: utc(t), stock: expeditionStock(o) });
      const chest = (o.structures ?? []).find(s => s.prefab === 'minotaurchest');
      const inLabyrinth = (/^BRICK(?:_GLOW)?$/.test(o.terrain?.terrain_type)
        && (seenStructs.has('dropperweb') || Boolean(guardian) || Boolean(chest)))
        || Boolean(guardian) || Boolean(chest);
      if (inLabyrinth) markMilestone('labyrinth_accessed', { day: frame.day, at: utc(t), stock: expeditionStock(o) });
      if (o.native_rl?.active === true && (o.native_rl?.specialist === 'ag' || o.native_rl?.last_rl_policy?.specialist === 'ag')) {
        if (!rlPolicyWasActive) expMetrics.rl_policy_activations++;
        rlPolicyWasActive = true;
        markMilestone('ag_engaged', { day: frame.day, at: utc(t) });
      }
      const rlReceiptReason = o.native_rl?.last_receipt?.handoff_reason;
      const deadGuardian = o.mobs?.some(m => m.prefab === 'minotaur' && m.dead === true);
      if (deadGuardian || chest || rlReceiptReason === 'guardian_killed' || rlReceiptReason === 'chest_spawned') {
        markMilestone('ag_killed', { day: frame.day, at: utc(t), stock: expeditionStock(o) });
      }
      if (chest?.opened === true) {
        markMilestone('minotaurchest_looted', { day: frame.day, at: utc(t), looted_prefabs: [] });
      }
    }
    if (frame.day >= dayCap && !expMilestones.ag_killed && !dayCapAbort.triggered) {
      dayCapAbort = { triggered: true, day: frame.day, at: utc(t) };
    }

    if (guardian) {
      markMilestone('ag_contact', {
        day: frame.day, at: utc(t), connected: guardian.guardian_approach === true, stock: expeditionStock(o),
      });
      frame.guardian = {
        connected: guardian.guardian_approach === true,
        targeting: guardian.targeting_player === true,
        attacking: guardian.attacking === true,
        distance: Number.isFinite(guardian.distance) ? guardian.distance : undefined,
      };
      // A visible attack animation can precede the local defense trace,
      // even before the intervening ground is known to be connected.
      if (frame.guardian.attacking && !segment.first_seen.guardian_animation)
        segment.first_seen.guardian_animation = { day: w.day, at: utc(t) };
      // A windup can be visible in the active encounter before control
      // returns to the bridge. Count its first appearance across both traces.
      const control = o.local_control;
      if (!segment.first_seen.guardian_windup && [control?.encounter?.trace, control?.trace].some(events =>
        Array.isArray(events) && events.some(e => e.event === 'attack_commit' && e.target_id === guardian.target_id))) {
        segment.first_seen.guardian_windup = { day: w.day, at: utc(t) };
        frame.windup = true;
      }
    }
    for (const name of sightings(o, guardian)) {
      if (segment.first_seen[name]) continue;
      (frame.first ??= []).push(name);
      segment.first_seen[name] = { day: w.day, at: utc(t) };
      if (['underground', 'seen_lichen', 'brick_footing', 'living_guardian'].includes(name))
        segment.first_seen[name].stock = expeditionStock(o);
    }
    if (replay != null) writeSync(replay, (execution.living_samples > 1 ? ',\n' : '[\n') + JSON.stringify(frame));
    // Local editors can project selected fields without re-reading the full trace.
    onSample?.(frame, o, segment.leg);
    previous = { frame, observation: o, managed: task || play };
  }
  endIdle();
  if (!execution.living_samples) throw new Error('No living in-game samples in this trace interval.');
  if (replay != null) writeSync(replay, '\n]\n');
  // Internal scoped stops do not all have command records. Do not credit
  // their successful acknowledgments as completed gameplay actions.
  const attempts = { succeeded: 0, failed: 0, cancelled: 0 };
  for (const [verb, row] of Object.entries(execution.by_verb)) {
    if (verb !== 'stop') for (const key of Object.keys(attempts)) attempts[key] += row[key];
  }
  const resolved = attempts.succeeded + attempts.failed;
  const total = resolved + attempts.cancelled;
  execution.non_stop = { ...attempts, total };
  execution.action_ok_pct = total ? 100 * attempts.succeeded / total : null;
  execution.resolved_ok_pct = resolved ? 100 * attempts.succeeded / resolved : null;
  execution.manual_takeover_rate = execution.manual_takeover_sessions / execution.sessions;
  for (const row of [execution, ...scorecard]) {
    for (const key of Object.keys(row)) if (key.endsWith('_s') || key === 'excess_over_5s') row[key] = seconds(row[key]);
  }
  const drains = [...flow.values()].sort((a, b) => b.seconds - a.seconds);
  for (const row of drains) row.seconds = seconds(row.seconds);

  expMetrics.gold_delay_s = seconds(expMetrics.gold_delay_s);
  expMetrics.food_crisis_s = seconds(expMetrics.food_crisis_s);
  expMetrics.light_crisis_s = seconds(expMetrics.light_crisis_s);
  expMetrics.stalls = execution.idle_over_5s + expMetrics.stall_failures;
  expMetrics.interventions = execution.manual_takeover_sessions + expMetrics.stop_commands;

  const progression = sanitizeProgression(progressionState);
  const hasRollback = expMetrics.rollbacks_detected > 0
    || progression?.is_restored === true
    || (progression?.rollbacks ?? 0) > 0
    || progression?.uninterrupted_valid === false;
  const hasManualTakeover = execution.manual_takeover_sessions > 0;
  const uninterrupted = !hasRollback && !hasManualTakeover;
  const expedition = {
    classification: uninterrupted ? 'uninterrupted' : 'assisted_retry',
    uninterrupted,
    has_rollback: hasRollback,
    has_manual_takeover: hasManualTakeover,
    progression,
    milestones: expMilestones,
    day_15_cap_abort: dayCapAbort,
    opportunistic_crafts: opportunisticCrafts,
    metrics: expMetrics,
  };
  return { execution, drains, milestones, scorecard, expedition };
}

export function analyzeTrace({ trace, bridgeDir, from, to, offset = 0,
  tier = 'historical', replay, onIdle, onSample, progressionState = null, dayCap = 15 } = {}) {
  const resolvedTrace = resolveTracePath({ trace, bridgeDir });
  const lower = from ? timestamp(from) : -Infinity, upper = to ? timestamp(to) : Infinity;
  if (upper <= lower) throw new Error('Choose an end time later than the start.');
  if (!tiers.includes(tier)) throw new Error('Unknown evaluation tier.');
  const fd = openSync(resolvedTrace, 'r');
  let out;
  try {
    const size = fstatSync(fd).size;
    if (!Number.isSafeInteger(offset) || offset < 0 || offset > size) throw new Error('Invalid trace byte offset.');
    const start = Math.max(offset, from ? seek(fd, size, lower) : 0);
    const window = { first_byte: null, next_byte: size };
    function* range() {
      for (const row of records(fd, start, size)) {
        if (row.t >= upper) { window.next_byte = row.offset; break; }
        if (row.t < lower) continue;
        window.first_byte ??= row.offset;
        yield row;
      }
    }
    if (replay) out = openSync(replay, 'wx', 0o600);
    const result = summarize(range(), tier, out, onIdle, onSample, { progressionState, dayCap });
    result.execution.window = window;
    return result;
  } finally {
    closeSync(fd);
    if (out != null) closeSync(out);
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const { values } = parseArgs({ options: {
    trace: { type: 'string' }, from: { type: 'string' }, to: { type: 'string' }, offset: { type: 'string' },
    report: { type: 'string' }, replay: { type: 'string' }, tier: { type: 'string' },
    progression: { type: 'string' }, 'day-cap': { type: 'string' }, help: { type: 'boolean' },
  } });
  if (values.help) {
    console.log(`node scripts/behavior-runner.mjs [--trace PATH] [--offset BYTE]
    [--from 2026-12-02T14:33:26Z] [--to 2026-12-02T14:40:24Z] [--tier ${tiers.join('|')}]
    [--progression PATH] [--day-cap 15] [--report .local/report.json] [--replay .local/frames.json]

When --trace is omitted, resolves .local/bridge/trace.latest.json if present,
falling back to .local/bridge/trace.jsonl.
Use one UTC interval [from, to) per attempt, starting before arming to capture
task and play ownership. Outputs require new filenames.
Action OK excludes stop receipts and includes cancellations in the denominator.
Resolved OK also excludes cancellations. Internal stop receipts can outnumber
stop commands. Manual takeover counts observed native input revocations.
Drains split the requested activity by mode, including native defense.
Time and resource deltas belong to the preceding sample. Gaps of 2 s or longer
are excluded. Stock changes include drops and gains as well as consumption.
Clear idle means stationary, lit, controls enabled, no command, threats or
defense. Some pauses are deliberate. Hungry means below 40. First sightings
can include restored items. seen_minotaur requires a live mob. living_guardian
also requires a connected approach. guardian_animation records the first
visible attack tag. guardian_windup records the first local attack_commit
for this Guardian in the active encounter or completed history. Neither
proves contact. Verify paired saves separately.
Expedition summary scores surface_ready, cave_entry_committed, ruins_entered,
labyrinth_accessed, ag_contact, ag_engaged, ag_killed, horn_picked_up,
minotaurchest_looted, yellowstaff_obtained, day_15_cap_abort, opportunistic
Ruins crafts, crisis/stall metrics, and uninterrupted vs assisted_retry status.
Tier is an analyst label. Verify independent seed assignments separately.`);
  } else {
    const progressionState = values.progression ? JSON.parse(readFileSync(values.progression, 'utf8')) : null;
    const dayCap = values['day-cap'] ? Number(values['day-cap']) : 15;
    const report = analyzeTrace({
      ...values,
      offset: Number(values.offset ?? 0),
      progressionState,
      dayCap,
    });
    const json = JSON.stringify(report, null, 2) + '\n';
    if (values.report) writeFileSync(values.report, json, { flag: 'wx', mode: 0o600 });
    else process.stdout.write(json);
  }
}
