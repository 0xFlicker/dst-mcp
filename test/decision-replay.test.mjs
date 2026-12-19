import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { opportunity, replayDecisions } from '../scripts/decision-replay.mjs';

function view() {
  return {
    lifecycle: 'in_game', world: { day: 2, phase: 'day', shard: 'surface', id: 'private-map', time_to_night: 300 },
    player: { prefab: 'wilson', x: 0, z: 0, health: { current: 150 }, sanity: { current: 120 },
      hunger: { current: 30, max: 150, percent: 0.2 }, controls_enabled: true, in_light: true, busy: false },
    inventory: { free_slots: 8, equipped: {}, counts: { carrot: 1, torch: 1 }, items: [
      { item_id: '1', prefab: 'carrot', count: 1, location: 'inventory', can_eat: true, hunger_value: 12.5 },
      { item_id: '2', prefab: 'torch', count: 1, location: 'inventory', percent: 1 },
    ] },
    recipes: {}, targets: [], structures: [], threats: [], exploration_points: [],
  };
}

function traceOf(t, first, rest, count = 7) {
  const dir = mkdtempSync(join(tmpdir(), 'dst-decisions-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const trace = join(dir, 'trace.jsonl');
  const lines = Array.from({ length: count }, (_, i) => JSON.stringify({
    at: new Date(1000 * i).toISOString(), event: 'observation', session: 'private-session',
    lifecycle: 'in_game', observation: i ? rest : first,
  }));
  writeFileSync(trace, lines.join('\n'));
  return trace;
}

test('objective replay cannot use later food, count repeats as opportunities or expose raw records', t => {
  const empty = view();
  empty.inventory.items.shift();
  empty.inventory.counts.carrot = 0;
  const missed = replayDecisions({ trace: traceOf(t, empty, view()), passes: 1 });
  assert.equal(missed.supported_windows, 0);
  const replay = replayDecisions({ trace: traceOf(t, view(), empty), passes: 3 });
  assert.equal(replay.idle_windows_over_5s, 1);
  assert.equal(replay.supported_windows, 1);
  assert.equal(replay.supported_window_s, 6);
  assert.deepEqual(replay.opportunities.eat, { windows: 1, window_s: 6 });
  assert.equal(replay.goals['surface/provisions'].evidence.eat, 1);
  assert.equal(replay.timing.calls, Object.keys(replay.goals).length * 3);
  assert.ok(replay.timing.decisions_per_s > 0);
  assert.doesNotMatch(JSON.stringify(replay), /private-/);
});

test('a five-second wait is not a long window and cannot yield a throughput claim', t => {
  const trace = traceOf(t, view(), view(), 6);
  const replay = replayDecisions({ trace });
  assert.equal(replay.supported_windows, 0);
  assert.equal(replay.timing.decisions_per_s, null);
  assert.throws(() => replayDecisions({ trace, passes: 0 }), /passes/);
});

test('pickup and work checks require live affordances, room, equipped tool and stationary work light', () => {
  const o = view(), pick = { verb: 'harvest', args: { target_id: '3' } };
  const target = { target_id: '3', product: 'carrot', action: 'PICK', x: 3, z: 0, approach: { reachable: false } };
  o.targets.push(target);
  assert.equal(opportunity(o, pick), null);
  target.approach.reachable = true;
  assert.equal(opportunity(o, pick), 'harvest_carrot');
  o.inventory.free_slots = 0;
  assert.equal(opportunity(o, pick), null);
  o.inventory.items[0].max_stack = 40;
  assert.equal(opportunity(o, pick), 'harvest_carrot');
  const work = { verb: 'work', args: { target_id: '3', action: 'MINE' } };
  target.action = 'MINE';
  assert.equal(opportunity(o, work), null);
  o.inventory.equipped.hands = { prefab: 'pickaxe' };
  assert.equal(opportunity(o, work), 'work_mine');
  o.world.shard = 'caves';
  assert.equal(opportunity(o, work), null);
  o.lights = [{ x: 0, z: 0, radius: 5 }];
  assert.equal(opportunity(o, work), 'work_mine');
  target.x = 40;
  assert.equal(opportunity(o, work), null);
});

test('a funded recipe needs native availability and refueling needs both items', () => {
  const o = view(), craft = { verb: 'craft', args: { recipe: 'rope' } };
  o.recipes.rope = { can_build: true, ingredients: [{ prefab: 'cutgrass', amount: 3 }] };
  assert.equal(opportunity(o, craft), null);
  o.inventory.counts.cutgrass = 3;
  assert.equal(opportunity(o, craft), 'craft_rope');
  o.recipes.rope.can_build = false;
  assert.equal(opportunity(o, craft), null);
  const fuel = { verb: 'refuel_lantern', args: { item_id: '4', fuel_id: '5' } };
  o.inventory.items.push({ item_id: '4', prefab: 'lantern', percent: 0.3 });
  assert.equal(opportunity(o, fuel), null);
  o.inventory.items.push({ item_id: '5', prefab: 'lightbulb', count: 1 });
  assert.equal(opportunity(o, fuel), 'refuel_lantern');
  assert.equal(opportunity(o, { verb: 'move_to', args: { x: 1, z: 0 } }), null);
});
