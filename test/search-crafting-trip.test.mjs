import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GameBridge } from '../src/bridge.mjs';

test('a pigskin search returns for two funded prototypes, confirms both, and resumes in the same task', () => {
  const bridge = new GameBridge();
  const tools = ['goldenpickaxe', 'goldenaxe'];
  const station = { target_id: '31', prefab: 'researchlab2', x: 32, z: 0, approach: { reachable: true, x: 30, z: 0 } };
  const counts = { torch: 1, twigs: 10, goldnugget: 4, cutgrass: 18, carrot: 8 };
  let x = 0, seq = 0;
  function exchange(results = []) {
    const here = Math.abs(x - station.x) <= 3;
    const recipes = { torch: { product: 'torch', ingredients: [{ prefab: 'twigs', amount: 2 }, { prefab: 'cutgrass', amount: 2 }] } };
    for (const name of tools) recipes[name] = { product: name, technology: { SCIENCE: 2 }, known: counts[name] === 1,
      needs_prototyper: !here && !counts[name], can_build: here && counts.goldnugget >= 2 && counts.twigs >= 4,
      ingredients: [{ prefab: 'twigs', amount: 4 }, { prefab: 'goldnugget', amount: 2 }] };
    const observation = { lifecycle: 'in_game', player: { prefab: 'wilson', x, z: 0, in_light: true,
      controls_enabled: true, health: { current: 150 }, hunger: { current: 130 } },
      world: { id: 'pigskin-search', shard: 'surface', day: 3, phase: 'day', time_to_night: 300 },
      inventory: { counts: { ...counts }, free_slots: 9, items: [
        { prefab: 'torch', item_id: '10', percent: 1, location: 'inventory' },
        { prefab: 'carrot', count: 8, item_id: '11', location: 'inventory', can_eat: true, hunger_value: 12.5 }] },
      targets: [], structures: [station], exploration_points: [{ x: x + 8, z: 0, passable: true }], recipes };
    return bridge.exchange({ session: 'opportunity', seq: ++seq, lifecycle: 'in_game', observation, results }).command;
  }
  function next(prev, result) {
    let command = exchange(prev ? [{ id: prev.id, status: 'succeeded', result }] : []);
    for (let i = 0; !command && i < 4; i++) command = exchange();
    assert.ok(command, bridge.tasks.active?.reason);
    return command;
  }
  exchange();
  const gather = { type: 'gather', product: 'pigskin', count: 2 };
  const play = bridge.play.start({ shopping_list: [gather, ...tools.map(recipe => ({ type: 'craft', recipe, count: 1 }))] });
  const walk = next();
  const child = bridge.tasks.active;
  assert.deepEqual(child.goal, gather);
  assert.deepEqual([walk.verb, walk.args], ['move_to', { x: 30, z: 0 }]);
  assert.deepEqual(child.plan.crafting_trip.goals.map(g => g.recipe), tools);
  assert.equal(child.plan.station_decision.choice, 'return');
  x = walk.args.x;
  let action = next(walk, { x, z: 0 });
  for (const name of tools) {
    assert.deepEqual([action.verb, action.args.recipe], ['craft', name]);
    counts[name] = 1;
    counts.twigs -= 4;
    counts.goldnugget -= 2;
    action = next(action, { product: name, gained: 1, count: 1 });
  }
  assert.equal(bridge.tasks.active.id, child.id);
  assert.deepEqual([action.verb, child.plan.exploration.need], ['move_to', 'pigskin']);
  assert.equal(counts.twigs, 2);
  assert.equal(bridge.play.status(play.id).milestones[0].status, 'running');
});
