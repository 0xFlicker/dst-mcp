import { appendFile, mkdir, writeFile } from 'node:fs/promises';
import { randomUUID } from 'node:crypto';
import { join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { buildIdentity, detectTrialInterruption, verifyRuntimeBuild } from './combat-trial.mjs';
import { provisionScenarios } from './provision-fixtures.mjs';

const terminal = new Set(['succeeded', 'failed', 'cancelled']);
const count = (observation, prefab) => observation.inventory?.counts?.[prefab] ?? 0;
const vital = observation => Object.fromEntries(['health', 'hunger', 'sanity']
  .map(name => [name, observation.player?.[name]?.current ?? null]));
const position = observation => ({ x: observation.player.x, z: observation.player.z });
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const requireCheck = (condition, message) => { if (!condition) throw new Error(message); };

export async function runProvisionTrial(trial, scenario, { bearing }) {
  trial.requireUninterrupted();
  const kind = provisionScenarios[scenario];
  requireCheck(kind, 'Unknown provision case');
  const nightMole = scenario === 'mole_stack_night';
  const stackMole = scenario === 'mole_stack' || nightMole;
  const shoppingProducts = ['carrot', scenario === 'shopping_equal' ? 'pumpkin' : 'meat'];
  const initialState = await trial.observe();
  await verifyRuntimeBuild(initialState);
  const origin = position(initialState.observation);
  const angle = bearing * Math.PI / 180;
  const waypoint = { x: origin.x + 12 * Math.cos(angle), z: origin.z + 12 * Math.sin(angle) };
  const roundId = randomUUID();
  const roundDir = join(trial.manifest.storage_root, 'attempts', roundId);
  await mkdir(roundDir, { recursive: true, mode: 0o700 });

  const recording = async () => trial.call('dst_record_status').catch(error => ({ error: error.message }));
  const start = { round_id: roundId, scenario, bearing, origin, waypoint,
    adapter: initialState.observation.adapter.version, build: await buildIdentity(), lag_compensation_off: true,
    snapshot_id: trial.manifest.baseline.snapshot_id, started_at: new Date().toISOString(), recording_start: await recording() };
  await writeFile(join(roundDir, 'started.json'), JSON.stringify(start, null, 2) + '\n', { flag: 'wx' });
  trial.onProgress({ stage: 'round_start', round_id: roundId, scenario });
  const evaluatorRequest = (op, args = {}) => trial.server.request({
    op, run_id: trial.manifest.run_id, round_id: roundId, ...args,
  });
  const evidence = { events: [], actions: [] };
  const ownerIds = [];
  trial.roundSession = initialState.session;
  trial.roundOwnerIds = ownerIds;
  const seenActions = new Set();
  const evaluatorEvents = [];
  const recordEvaluatorEvent = event => {
    if (event.run_id === trial.manifest.run_id && event.round_id === roundId) evaluatorEvents.push(event);
  };
  let lastState = initialState;
  let fixtureReady = false, failure, evaluatorInitial, evaluator;

  function checkState(state, action) {
    lastState = state;
    trial.interrupt(detectTrialInterruption({ state, expectedSession: initialState.session, action, ownerIds }));
    trial.requireUninterrupted();
    requireCheck(state.lifecycle === 'in_game', 'Provision trial lost its living survivor');
    return state.observation;
  }

  async function mark(kind, details = {}) {
    evidence.events.push({ kind, at: new Date().toISOString(), state_seq: lastState.observation_seq,
      ...details, recording: await recording() });
  }

  async function waitForNativeRelease() {
    const deadline = Date.now() + 4_000;
    while (Date.now() < deadline) {
      const state = await trial.observe();
      const observation = checkState(state);
      if (state.autonomy?.state === 'idle' && !observation.local_control?.owner_id
        && !observation.player.busy && observation.screen !== 'MapScreen') return observation;
      await sleep(100);
    }
    throw new Error('Earlier native action did not release its owner or animation');
  }

  async function waitForVisibleFixture() {
    const deadline = Date.now() + 7_000;
    while (Date.now() < deadline) {
      const observation = checkState(await trial.observe());
      const kit = count(observation, 'torch') === 1 && count(observation, 'twigs') >= 2
        && count(observation, 'cutgrass') >= 2;
      const pickups = shoppingProducts.every(prefab => observation.targets?.some(target =>
        target.product === prefab && target.action === 'PICKUP'));
      const ready = {
        shopping: count(observation, 'carrot') >= 8 && pickups
          && (scenario === 'shopping_equal' || observation.inventory.full),
        mole: count(observation, 'carrot') >= 8 && observation.mobs?.some(mob => mob.prefab === 'mole')
          && (!stackMole || count(observation, 'rocks') >= 4),
        ration: count(observation, 'meat') === 2
          && (scenario !== 'ration_beard' || observation.inventory.beard?.counts?.smallmeat === 2)
          && (scenario !== 'ration_critical_alternative' || count(observation, 'carrot') === 1),
        cooking: count(observation, 'carrot') === 1 && count(observation, 'pumpkin') === 1
          && (count(observation, 'meat') === 3 || count(observation, 'green_cap') === 1)
          && observation.structures?.some(site => site.prefab === 'campfire'
            && observation.lights?.some(light => String(light.target_id) === String(site.target_id))),
      };
      if (kit && ready[kind]) return observation;
      await sleep(100);
    }
    throw new Error(`Expected ${kind} inventory, source or environmental setup did not replicate visibly`);
  }

  async function perform(name, args, walk) {
    const before = await waitForNativeRelease();
    if (walk) walk.push(position(before));
    const issued = await trial.call(name, args);
    requireCheck(issued.id, `${name} did not return an action ID`);
    ownerIds.push(issued.id);
    for (const deadline = Date.now() + 25_000; Date.now() < deadline;) {
      const { action, state } = await trial.call('dst_action_status', { id: issued.id, wait_ms: walk ? 0 : 500 });
      const observation = checkState(state, action);
      if (walk) walk.push(position(observation));
      if (!terminal.has(action.status)) {
        if (walk) await sleep(100);
        continue;
      }
      evidence.actions.push(action);
      await mark('action_end', { id: action.id, status: action.status, values: vital(observation) });
      requireCheck(action.status === 'succeeded', action.error ?? `${name}: ${action.status}`);
      return observation;
    }
    throw new Error(`${name} exceeded its trial deadline`);
  }

  async function runTask(goal, walk) {
    await waitForNativeRelease();
    const started = await trial.call('dst_task_start', { goal, timeout_seconds: 30,
      ...(nightMole ? { standing_orders: { rocks: 0 } } : {}) });
    ownerIds.push(started.id);
    let task;
    const deadline = Date.now() + 34_000;
    let visibleMole, reservedBait;
    const visibleBaits = new Set();
    while (Date.now() < deadline) {
      const response = await trial.call('dst_task_status', { id: started.id, wait_ms: 100 });
      task = response.task;
      for (const action of [...(task.recent_actions ?? []), task.child_action].filter(Boolean)) {
        if (action.id && !ownerIds.includes(action.id)) ownerIds.push(action.id);
      }
      const observation = checkState(response.state, task.status === 'cancelled' ? { ...task, error: task.reason } : null);
      if (walk) walk.push(position(observation));
      if (kind === 'mole') {
        const mole = observation.mobs?.find(mob => mob.prefab === 'mole');
        if (mole?.attackable && !visibleMole) {
          visibleMole = mole.target_id;
          await mark('client_emergence', { target_id: visibleMole, hand: observation.inventory.equipped?.hands ?? null });
        }
        const reservation = task.plan?.reserve_bait;
        if (reservation && !reservedBait) {
          reservedBait = reservation.id;
          await mark('client_reserved_bait', { target_id: reservedBait, x: reservation.x, z: reservation.z });
        }
        const baits = observation.targets?.filter(target =>
          ['flint', 'rocks'].includes(target.product) && target.action === 'PICKUP') ?? [];
        for (const bait of baits) {
          if (visibleBaits.has(bait.target_id)) continue;
          visibleBaits.add(bait.target_id);
          await mark('client_ground_bait', { target_id: bait.target_id, prefab: bait.product, x: bait.x, z: bait.z });
        }
      }
      for (const action of task.recent_actions ?? []) {
        if (seenActions.has(action.id)) continue;
        seenActions.add(action.id);
        evidence.actions.push(action);
        await mark('task_action', { id: action.id, verb: action.verb, args: action.args,
          counts: observation.inventory.counts, beard: observation.inventory.beard?.counts ?? null, values: vital(observation) });
      }
      if (terminal.has(task.status)) return task;
      await sleep(80);
    }
    throw new Error(task?.reason ?? 'Managed objective exceeded its trial deadline');
  }

  async function shopping(before) {
    const goal = { type: 'travel', waypoints: [waypoint] };
    const shoppingList = shoppingProducts.map(product => ({ type: 'gather', product, count: count(before, product) + 1 }));
    evidence.shopping = await trial.call('dst_plan', { goal, shopping_list: shoppingList });
    evidence.shopping_sources = before.targets.filter(target => shoppingProducts.includes(target.product)
      && target.action === 'PICKUP').map(target => {
      const extra_distance = distance(before.player, target) + distance(target, waypoint) - distance(before.player, waypoint);
      return { target_id: target.target_id, product: target.product, extra_distance,
        score: 1 / (1 + Math.max(0, extra_distance) / 8), reachable: target.approach?.reachable ?? null };
    });
    const choice = evidence.shopping.shopping_choice;
    const walk = [];
    if (scenario === 'shopping_full') {
      requireCheck(before.inventory.full && !choice, 'Full pack unexpectedly selected a shopping pickup');
      walk.push(position(before));
    } else {
      requireCheck(choice, 'Planner did not offer a shopping pickup');
      if (scenario === 'shopping_stack_room') requireCheck(before.inventory.full, 'Observed pack is not full');
      if (scenario === 'shopping_equal') {
        const scores = shoppingProducts.map(product => evidence.shopping_sources.find(target =>
          target.product === product && Math.abs(target.extra_distance) < 0.01)?.score);
        requireCheck(scores.every(value => Number.isFinite(value) && Math.abs(1 - value) < 0.001),
          'Both equal-score sources must be visible');
        requireCheck(choice.index === 0, 'Equal score did not preserve shopping list order');
      }
      const target = before.targets.find(target => String(target.target_id) === String(choice.target_id));
      requireCheck(target?.action === 'PICKUP' && target.product === choice.goal.product, 'Ranked shopping source is not a visible pickup');
      const after = await perform('dst_harvest', { target_id: String(target.target_id) }, walk);
      evidence.shopping_pickup = { target_id: target.target_id, product: target.product, predicted_extra_distance: choice.extra_distance,
        inventory_delta: count(after, target.product) - count(before, target.product), position: position(after) };
      requireCheck(evidence.shopping_pickup.inventory_delta === 1, 'Actual shopping pickup did not add one unit');
    }
    evidence.task = await runTask(goal, walk);
    const landing = walk.at(-1);
    const sampledDistance = walk.reduce((sum, point, index) => index > 0 ? sum + distance(point, walk[index - 1]) : sum, 0);
    evidence.shopping_walk = { sample_count: walk.length, sampled_distance: sampledDistance,
      extra_distance_to_landing: sampledDistance - distance(walk[0], landing), remaining: distance(landing, waypoint) };
    requireCheck(evidence.task.status === 'succeeded', evidence.task.reason ?? 'Shopping route did not resume and arrive');
    if (scenario === 'shopping_full') {
      const after = checkState(await trial.observe());
      requireCheck(shoppingProducts.every(prefab => count(before, prefab) === count(after, prefab)),
        'Full pack changed food capacity or inventory during passage');
    }
  }

  async function cooking(before) {
    const needed = vital(before);
    const fire = before.structures?.find(site => ['campfire', 'firepit'].includes(site.prefab)
      && before.lights?.some(light => String(light.target_id) === String(site.target_id)));
    const raw = before.player.sanity.percent < before.player.health.percent ? 'green_cap' : 'meat';
    const cooked = raw === 'green_cap' ? 'green_cap_cooked' : 'cookedmeat';
    const item = before.inventory.items.find(candidate => candidate.prefab === raw);
    requireCheck(fire && item, 'Observed kit did not supply cooking for the current vital need');
    evidence.cooking = { before: needed, raw: item, typed_gaps: ['carrot', 'pumpkin'] };
    const after = await perform(`dst_cook_${raw}`, { item_id: String(item.item_id), target_id: String(fire.target_id) });
    const meal = after.inventory.items.find(candidate => candidate.prefab === cooked);
    evidence.cooking.raw_delta = count(after, raw) - count(before, raw);
    evidence.cooking.cooked_delta = count(after, cooked) - count(before, cooked);
    evidence.cooking.cooked = meal ?? null;
    requireCheck(evidence.cooking.raw_delta === -1 && evidence.cooking.cooked_delta === 1 && meal,
      'Cooking must consume one raw unit and deliver one cooked serving');
    const fed = await perform('dst_eat', { item_id: String(meal.item_id) });
    evidence.cooking.vital_delta = Object.fromEntries(Object.entries(vital(fed)).map(([name, value]) =>
      [name, value == null ? null : value - vital(after)[name]]));
    requireCheck(count(fed, cooked) === count(after, cooked) - 1, 'Cooked serving was not consumed');
    const intended = raw === 'green_cap' ? 'sanity' : 'health';
    requireCheck(evidence.cooking.vital_delta[intended] > 0,
      `Cooked ${raw} did not improve the selected ${intended} need at this freshness`);
  }

  function scoreMole(before, after) {
    const actions = evidence.actions.filter(action => action.status === 'succeeded');
    const drop = actions.find(action => action.verb === 'drop_item');
    const hunt = actions.find(action => action.verb === 'attack');
    const reservation = evidence.events.find(event => event.kind === 'client_reserved_bait');
    const looseSightings = evidence.events.filter(event => event.kind === 'client_ground_bait' && event.prefab === 'flint');
    const looseSight = reservation
      ? looseSightings.find(event => event.target_id === reservation.target_id)
      : looseSightings.length === 1 ? looseSightings[0] : null;
    const observedBait = drop?.result ?? looseSight ?? reservation;
    const baitId = observedBait?.target_id;
    const recovered = actions.find(action => action.verb === 'harvest' && String(action.args?.target_id) === String(baitId));
    const activeBait = after.targets?.some(target => String(target.target_id) === String(baitId));
    const huntIndex = actions.indexOf(hunt), recoveryIndex = actions.indexOf(recovered);
    const workResumed = actions.slice((hunt ? huntIndex : recoveryIndex) + 1).some(action =>
      action.verb === 'harvest' && action.result?.product === 'twigs');
    const mineral = stackMole ? 'rocks' : 'flint';
    evidence.mole = { bait_id: baitId ?? null, drop: drop ?? null, hunt: hunt ?? null, recovered: recovered ?? null,
      bait_sighting: observedBait ? { x: observedBait.x, z: observedBait.z, prefab: mineral } : null,
      bait_still_visible: Boolean(activeBait), work_resumed: workResumed, mineral_delta: count(after, mineral) - count(before, mineral),
      morsel_delta: count(after, 'smallmeat') - count(before, 'smallmeat') };
    if (scenario === 'mole_unused') {
      requireCheck(recovered?.result?.gained === 1 && evidence.mole.mineral_delta === 1 && workResumed,
        'Unused bait recovery lacked the exact one-unit pickup or resumption of work');
      return;
    }
    if (stackMole) {
      requireCheck(drop?.result?.target_id && drop.result.dropped, 'Stack split lacked a verified native drop and ground ID');
      requireCheck(evidence.mole.mineral_delta === (recovered ? 0 : -1), 'Stack mineral total does not match recovery or loss');
    }
    requireCheck(hunt?.result?.killed && evidence.mole.morsel_delta >= 1, 'Mole kill and separate morsel pickup were not both confirmed');
    requireCheck(workResumed, 'Useful work did not resume after the mole hunt');
    requireCheck(recovered || baitId && !activeBait, 'Bait loss or recovery could not be distinguished');
  }

  function scoreRation(before, after) {
    const actions = evidence.actions.filter(action => action.status === 'succeeded');
    const firstEat = actions.find(action => action.verb === 'eat');
    const withdrawals = actions.filter(action => action.verb === 'beard_transfer' && action.args.direction === 'withdraw');
    const meatDelta = count(after, 'meat') - count(before, 'meat');
    evidence.ration = { before: vital(before), after: vital(after), meat_delta: meatDelta, first_eat: firstEat ?? null, withdrawals };
    const eaten = firstEat?.result?.product ?? firstEat?.result?.prefab
      ?? before.inventory.items.find(item => String(item.item_id) === String(firstEat?.args?.item_id))?.prefab;
    if (scenario === 'ration_reserve') requireCheck(meatDelta === 0
      && !actions.some(action => action.verb === 'eat' && action.result?.product === 'meat'),
      'Ordinary hunger used a reserved meat');
    if (scenario === 'ration_critical_alternative') requireCheck(eaten === 'carrot' && meatDelta === 0, 'Critical hunger did not choose the alternative meal while preserving both meats');
    if (scenario === 'ration_critical_reserve') requireCheck(eaten === 'meat' && meatDelta === -1, 'Critical hunger did not release one reserved meat');
    if (scenario === 'ration_beard') {
      const withdraw = withdrawals[0], transferred = withdraw?.result;
      requireCheck(withdraw && firstEat && actions.indexOf(withdraw) < actions.indexOf(firstEat)
        && transferred?.product === 'smallmeat' && transferred.carried === 2 && transferred.hidden === 0
        && firstEat.result?.product === 'smallmeat' && firstEat.result.consumed === 1 && meatDelta === 0,
      'Beard withdrawal, confirmed carriage, and subsequent eating were not all observed in order');
    }
  }

  try {
    requireCheck(start.recording_start.outputActive && !start.recording_start.outputPaused,
      'Start an active DST OBS recording before the provision trials');
    trial.server.on('trial', recordEvaluatorEvent);
    evidence.setup_recording_before = await recording();
    evaluatorInitial = await evaluatorRequest('trial_provision_setup', { scenario, bearing });
    evidence.setup_recording_after = await recording();
    fixtureReady = true;
    const before = await waitForVisibleFixture();
    evidence.initial = { values: vital(before), inventory: before.inventory, position: position(before) };
    await mark('fixture_visible');
    if (kind === 'shopping') await shopping(before);
    if (kind === 'cooking') await cooking(before);
    if (kind === 'mole' || kind === 'ration') {
      if (nightMole) {
        const rocks = before.inventory.items.find(item => item.prefab === 'rocks' && item.count >= 2);
        requireCheck(before.world.phase === 'night' && before.inventory.equipped.hands?.prefab === 'lantern'
          && rocks, 'Night replay needs replicated darkness, held lantern and loose mineral units');
        await perform('dst_drop_item', { item_id: String(rocks.item_id) });
      }
      const goal = kind === 'mole'
        ? { type: 'gather', product: 'twigs', count: 7 }
        : { type: 'travel', waypoints: [waypoint] };
      evidence.task = await runTask(goal);
      let after = checkState(await trial.observe());
      if (nightMole && evidence.task.status === 'succeeded' && evidence.actions.some(action => action.verb === 'attack' && action.result?.killed)) {
        const split = evidence.actions.find(action => action.verb === 'drop_item' && action.result?.dropped);
        const bait = after.targets?.find(target => String(target.target_id) === String(split?.result?.target_id)
          && target.product === 'rocks' && target.action === 'PICKUP' && target.approach?.reachable === true);
        if (bait) {
          const rocks = count(after, 'rocks');
          after = await perform('dst_harvest', { target_id: String(bait.target_id) });
          requireCheck(count(after, 'rocks') === rocks + 1, 'Exact bait pickup did not add one rock');
        }
      }
      evidence.final = { values: vital(after), inventory: after.inventory, position: position(after) };
      if (kind === 'mole') {
        scoreMole(before, after);
        requireCheck(evidence.task.status === 'succeeded', evidence.task.reason ?? 'Gathering objective failed');
      } else scoreRation(before, after);
    }
  } catch (error) {
    failure = error.message;
    if (error.code === 'mcp_transport_error') trial.interrupt({ kind: 'transport_failure', source: 'mcp_transport', reason: failure });
    const active = lastState.active_action ?? lastState.active_task?.id;
    if (!trial.interruption && !trial.server.stopping && !trial.server.exited && ownerIds.includes(active)) {
      try {
        checkState(await trial.observe());
        const stopped = await trial.call('dst_stop');
        if (stopped.id) ownerIds.push(stopped.id);
      } catch (error) { failure += ` Stop failed: ${error.message}`; }
    }
  }
  if (fixtureReady && !trial.server.stopping && !trial.server.exited) {
    try {
      const score = await evaluatorRequest('trial_provision_score');
      evaluator = { round_id: roundId, initial: evaluatorInitial.initial, final: score.final, events: evaluatorEvents };
      await evaluatorRequest('trial_provision_end');
    } catch (error) { failure = [failure, error.message].filter(Boolean).join(' '); }
  }
  trial.server.off('trial', recordEvaluatorEvent);
  if (!evaluator && evaluatorEvents.length) evaluator = { round_id: roundId, initial: evaluatorInitial?.initial, events: evaluatorEvents };
  if (kind === 'mole' && evaluator && evidence.mole) {
    const events = evaluator.events ?? [];
    const expectedHand = stackMole ? 'lantern' : null;
    const sighting = evidence.mole.bait_sighting;
    const candidates = events.filter(event => event.kind === 'ground_bait'
      && event.prefab === sighting?.prefab && event.count === 1 && distance(event, sighting) <= 0.65);
    const bait = candidates.length === 1 ? candidates[0] : null;
    evidence.mole.bait_server_id = bait?.id ?? null;
    const loss = events.find(event => event.kind === 'bait_removed_from_ground' && event.id === bait?.id
      && ['mole', 'consumed_or_removed'].includes(event.disposition));
    const emergence = events.find((event, index) => event.kind === 'mole_state' && bait
      && event.above === true && event.bait_id === bait.id
      && events.slice(0, index).some(earlier => earlier.kind === 'mole_state'
        && earlier.id === event.id && earlier.above === false));
    const hit = emergence && events.find(event => event.kind === 'mole_hit' && event.id === emergence.id
      && event.elapsed >= emergence.elapsed && (event.hand?.prefab ?? null) === expectedHand);
    evidence.mole.server_emergence = emergence ?? null;
    if (!failure && scenario !== 'mole_unused' && (!hit
      || !events.some(event => event.kind === 'mole_death' && event.id === hit.id && event.credited_to_wilson && event.elapsed >= hit.elapsed))) {
      failure = 'Independent evaluator did not confirm emergence, a hit with the intended hands, and death';
    } else if (!failure && (!bait || !evidence.mole.recovered && !loss)) {
      failure = 'Independent evaluator did not confirm one exact bait unit with evidence of recovery or loss';
    }
  }
  if (evaluator) {
    const earliest = evidence.setup_recording_before?.outputDuration;
    const latest = evidence.setup_recording_after?.outputDuration;
    if (Number.isFinite(earliest) && Number.isFinite(latest) && latest >= earliest) {
      for (const event of evaluator.events ?? []) {
        event.recording_offset_bounds_ms = [earliest, latest].map(value => Math.round(value + event.elapsed * 1000));
      }
    }
    if (kind === 'cooking' && !failure) {
      const cooked = evidence.cooking.cooked;
      const additions = evaluator.events.filter(event => event.kind === 'cooked_item_added'
        && event.prefab === cooked.prefab && event.count === 1
        && Math.abs(event.freshness - cooked.perish_percent) < 0.04);
      const created = additions.length === 1 ? additions[0] : null;
      const consumed = evaluator.events.filter(event => event.kind === 'food_eaten'
        && event.food?.prefab === cooked.prefab && event.elapsed >= created?.elapsed);
      const eaten = consumed.length === 1 ? consumed[0] : null;
      evidence.cooking.evaluator_ids = { output: created?.id ?? null, consumed: eaten?.food?.id ?? null };
      if (!created || !eaten) failure = 'Independent evaluator did not confirm the unique cooked output and its consumption';
    }
  }
  const result = { ...start, finished_at: new Date().toISOString(), recording_end: await recording(), fixture_ready: fixtureReady,
    outcome: trial.interruption ? 'interrupted' : failure || !evaluator ? 'failed' : 'passed',
    failure, interrupted: trial.interruption, evidence, evaluator };
  await trial.evaluatorWrites;
  await writeFile(join(roundDir, 'result.json'), JSON.stringify(result, null, 2) + '\n', { flag: 'wx' });
  await appendFile(join(trial.manifest.storage_root, 'results.jsonl'), JSON.stringify(result) + '\n');
  if (fixtureReady && !trial.interruption && !trial.server.stopping && !trial.server.exited) {
    try {
      await waitForNativeRelease();
      const checkpoint = await trial.server.request({ op: 'checkpoint' });
      requireCheck(checkpoint.world_id === trial.manifest.baseline.world_id,
        'Terminal checkpoint returned a different owned world');
      await writeFile(join(roundDir, 'terminal-checkpoint.json'), JSON.stringify(checkpoint, null, 2) + '\n', { flag: 'wx' });
    } catch (error) {
      await writeFile(join(roundDir, 'terminal-checkpoint-error.json'), JSON.stringify({ error: error.message }, null, 2) + '\n', { flag: 'wx' });
      trial.onProgress({ stage: 'terminal_checkpoint_error', round_id: roundId, error: error.message });
    }
  }
  trial.onProgress({ stage: 'round_result', round_id: roundId, scenario, outcome: result.outcome, failure });
  return result;
}
