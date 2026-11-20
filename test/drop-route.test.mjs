import test from 'node:test';
import assert from 'node:assert/strict';
import { chooseDropApproach } from '../src/drop-route.mjs';
import { crossesCollider } from '../src/station-route.mjs';

const pickup = (prefab, target_id, x, z, reachable = true) =>
  ({ prefab, target_id, x, z, action: 'PICKUP', approach: { reachable } });

test('reachable receipt IDs take precedence over nearer matching ground stacks', () => {
  const wanted = pickup('rocks', 'original', 4, 0);
  const other = pickup('rocks', 'other', 1, 0);
  const observation = { player: { x: 0, z: 0 }, targets: [other, wanted] };
  assert.deepEqual(chooseDropApproach(observation, [wanted]), { verb: 'harvest', args: { target_id: 'original' } });
  assert.deepEqual(chooseDropApproach({ ...observation, targets: [other] }, [wanted]), { verb: 'harvest', args: { target_id: 'other' } });
});

test('short witnessed flanks collect all four drops behind the opened sinkhole in the Mac encounter geometry', () => {
  const obstacles = [{ x: 39.68, z: 147.50, clearance: 1.5 }];
  const remaining = [
    pickup('rocks', 'r1', 40.01, 149.01), pickup('flint', 'f1', 40.89, 146.53),
    pickup('rocks', 'r2', 38.85, 149.49), pickup('flint', 'f2', 38.33, 146.70),
  ];
  const receipt = remaining.map(({ prefab, target_id }) => ({ prefab, target_id }));
  let player = { x: 40.827, z: 148.483 }, moves = 0, visited = [];
  for (let i = 0; i < 20 && remaining.length; ++i) {
    const exploration_points = Array.from({ length: 8 }, (_, j) =>
      ({ x: player.x + 12 * Math.cos(j * Math.PI / 4), z: player.z + 12 * Math.sin(j * Math.PI / 4) }))
      .filter(p => !crossesCollider(obstacles, player, p));
    const targets = remaining.map(t => ({ ...t, approach: { reachable: !crossesCollider(obstacles, player, t) } }));
    const plan = chooseDropApproach({ player, targets, obstacles, exploration_points }, receipt, visited);
    assert.ok(plan);
    if (plan.verb === 'move_to') {
      assert.ok(!crossesCollider(obstacles, player, plan.args));
      assert.ok(Math.hypot(plan.args.x - player.x, plan.args.z - player.z) <= 6.001);
      visited.push(player, plan.args);
      player = plan.args;
      moves++;
    } else {
      const index = remaining.findIndex(t => t.target_id === plan.args.target_id);
      assert.ok(index >= 0 && targets[index].approach.reachable);
      [player] = remaining.splice(index, 1);
      visited = [];
    }
  }
  assert.equal(remaining.length, 0);
  assert.ok(moves > 0);
});

test('a detached or blocked corridor never certifies a shortcut and a spent waypoint is skipped', () => {
  const player = { x: 0, z: 0 }, target = pickup('rocks', 'r', 2.5, 0, false);
  const observation = { player, targets: [target], obstacles: [{ x: 1, z: 0, clearance: 0.8 }],
    map_corridors: [{ x: 1, z: 1, to_x: 1, to_z: 6 }, { ...player, to_x: 8, to_z: 0 }] };
  assert.equal(chooseDropApproach(observation, [target]), null);
  observation.map_corridors.push({ ...player, to_x: 0, to_z: 2 });
  const step = chooseDropApproach(observation, [target]);
  assert.deepEqual(step, { verb: 'move_to', args: { x: 0, z: 2 } });
  assert.equal(chooseDropApproach(observation, [target], [step.args]), null);
});
