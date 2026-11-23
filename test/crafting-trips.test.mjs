import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GameBridge } from '../src/bridge.mjs';

test('a play session mines the second pair of nuggets before one alchemy visit for both prototypes', () => {
  const bridge = new GameBridge();
  const tools = ['goldenpickaxe', 'goldenaxe'];
  const learned = new Set();
  const counts = { torch: 1, carrot: 8, pickaxe: 1, goldnugget: 2, twigs: 10, cutgrass: 2 };
  const pick = { item_id: '11', prefab: 'pickaxe', location: 'equipped', equipped: 'hands', percent: 1 };
  const station = { target_id: '80', prefab: 'researchlab2', x: 32, z: 0,
    approach: { reachable: true, x: 30, z: 0 } };
  let x = 0, sequence = 0;
  let targets = [{ target_id: '60', prefab: 'rock2', x: 2, z: 0, distance: 2, action: 'MINE',
    required_tool: 'pickaxe', products: ['rocks', 'goldnugget'], approach: { reachable: true } }];
  function exchange(results = []) {
    const atEngine = Math.abs(x - station.x) <= 4;
    const recipes = { torch: { product: 'torch', ingredients: [{ prefab: 'twigs', amount: 2 }, { prefab: 'cutgrass', amount: 2 }] } };
    for (const tool of tools) {
      recipes[tool] = { product: tool, known: learned.has(tool), supported: true, amount: 1, technology: { SCIENCE: 2 },
        needs_prototyper: !atEngine && !learned.has(tool), can_build: (atEngine || learned.has(tool)) && counts.goldnugget >= 2 && counts.twigs >= 4,
        ingredients: [{ prefab: 'twigs', amount: 4 }, { prefab: 'goldnugget', amount: 2 }] };
    }
    const observation = { lifecycle: 'in_game', player: { prefab: 'wilson', x, z: 0, controls_enabled: true,
      in_light: true, health: { current: 150 }, hunger: { current: 150 }, skills: ['wilson_torch_7'] },
      world: { id: 'trip-world', shard: 'surface', day: 7, phase: 'day', time_to_night: 300 },
      inventory: { counts: { ...counts }, free_slots: 9, items: [pick,
        { item_id: '12', prefab: 'torch', location: 'inventory', percent: 1 },
        { item_id: '13', prefab: 'carrot', count: 8, location: 'inventory', hunger_value: 12.5, can_eat: true }],
        equipped: { hands: pick } },
      structures: [{ ...station, distance: station.x - x }], targets, recipes };
    return bridge.exchange({ session: 'trip', seq: ++sequence, lifecycle: 'in_game', observation, results }).command;
  }
  function next(action, result) {
    let command = exchange(action ? [{ id: action.id, status: 'succeeded', result }] : []);
    for (let frame = 0; !command && frame < 4; frame++) command = exchange();
    assert.ok(command, bridge.tasks.active?.reason ?? bridge.play.active?.reason);
    return command;
  }
  exchange();
  const play = bridge.play.start({ shopping_list: tools.map(recipe => ({ type: 'craft', recipe, count: 1 })),
    until_day: 7, standing_orders: { goldnugget: 0 } });
  const mine = next();
  assert.deepEqual([mine.verb, mine.args.target_id], ['work', '60']);
  targets = [{ target_id: '61', prefab: 'goldnugget', product: 'goldnugget', action: 'PICKUP', count: 2,
    x: 2, z: 0, distance: 2, approach: { reachable: true } }];
  const pickup = next(mine, { action: 'MINE', depleted: true });
  assert.deepEqual([pickup.verb, pickup.args.target_id], ['harvest', '61']);
  targets = [];
  counts.goldnugget += 2;
  const walk = next(pickup, { gained: 2, product: 'goldnugget' });
  assert.equal(walk.verb, 'move_to');
  assert.deepEqual(walk.args, { x: 30, z: 0 });
  x = walk.args.x;
  let action = next(walk, { x, z: 0 });
  for (const [index, tool] of tools.entries()) {
    assert.deepEqual([action.verb, action.args.recipe], ['craft', tool]);
    counts[tool] = 1;
    counts.goldnugget -= 2;
    counts.twigs -= 4;
    learned.add(tool);
    const result = { product: tool, gained: 1, count: 1 };
    if (index + 1 < tools.length) action = next(action, result);
    else exchange([{ id: action.id, status: 'succeeded', result }]);
  }
  for (let frame = 0; frame < 8; frame++) exchange();
  assert.deepEqual(bridge.play.status(play.id).milestones.map(m => m.status), ['succeeded', 'succeeded']);
  assert.equal(counts.twigs, 2);
  assert.equal(counts.cutgrass, 2);
});
