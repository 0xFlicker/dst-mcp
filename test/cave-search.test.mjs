import assert from 'node:assert/strict';
import { test } from 'node:test';
import { caveSearchInterest } from '../src/cave-forage.mjs';
import { createNavigation, observeNavigation, searchSector } from '../src/navigation.mjs';
import { createSurvivalMemory, planSurvival } from '../src/survival.mjs';

const goal = { type: 'scout', prefab: 'dropperweb' };
const land = (x, z, terrain_type) => ({ x, z, terrain_type, passable: true, road: false });

// Keep supplies fixed to compare route choices independently of arrival,
// resource pickups, pursuit, and lamp maintenance in the original observations.
function scout(terrain, fog_frontiers, map_samples = [], structures = [], searched = []) {
  const lamp = { prefab: 'lantern', item_id: 'lamp', percent: 0.9, location: 'equipped', count: 1 };
  const observation = {
    lifecycle: 'in_game', world: { shard: 'caves', day: 6, phase: 'day' },
    player: { x: terrain.x, z: terrain.z, health: { current: 150 }, hunger: { current: 150, max: 150 },
      in_light: true, busy: false, controls_enabled: true },
    inventory: { items: [lamp], counts: { lantern: 1, lightbulb: 20 }, equipped: { hands: lamp } },
    terrain, fog_frontiers, map_samples, structures, targets: [], threats: [], recipes: {},
  };
  const navigation = observeNavigation({ ...createNavigation(), searched }, observation);
  return planSurvival(observation, goal, createSurvivalMemory(observation, goal, navigation));
}

test('World 11 mud fork follows the unflagged brick near bulbs and stops short of the fog', () => {
  const south = { ...land(-326, -572, 'BRICK'), approach_x: -326, approach_z: -556 };
  const step = scout(land(-326, -528, 'MUD'), [land(-309, -511, 'TRIM'), south],
    [land(-313.4, -557.46, 'MUD')], [{ prefab: 'flower_cave', x: -317, z: -558 }]);
  assert.deepEqual(step.command, { verb: 'move_to', args: { x: -326, z: -556 } });
  assert.equal(step.exploration.destination.z, -572);
  assert.equal(step.status, 'running', 'The terrain cue is not a web sighting.');
});

test('World 18 east bank favors a revealed mud landing beyond the Ruins tiles', () => {
  const bank = { ...land(414.38, 385.52, 'MUD'), native_route: true };
  const step = scout(land(394, 377, 'UNDERROCK'), [land(385, 399, 'BRICK'), bank],
    [land(366, 377, 'TILES'), bank]);
  assert.deepEqual(step.command, { verb: 'move_to', args: { x: bank.x, z: bank.z, native_route: true } });
});

test('the entrance bonus uses nearby witnessed solid mud and bulbs and ends on brick', () => {
  const entrance = land(24, 0, 'BRICK_GLOW'), opposite = land(-24, 0, 'BRICK');
  const bank = land(20, 0, 'MUD');
  const flower = { x: 18, z: 4, prefab: 'flower_cave_triple' };
  const origin = land(0, 0, 'UNDERROCK');
  const score = (terrain, sample, structures = []) => caveSearchInterest({ player: origin, terrain },
    { coverage: [sample], structures }, 'dropperweb');
  const clear = score(origin, bank, [flower]);
  assert.ok(clear(entrance) > score(origin, bank)(entrance));
  assert.ok(clear(entrance) > clear(opposite));
  for (const invalid of [{ ...bank, passable: false }, { ...bank, overhang: true }, land(60, 0, 'MUD')]) {
    const blocked = score(origin, invalid, [flower]);
    assert.equal(blocked(entrance), blocked(opposite));
  }
  const onBrick = score(land(0, 0, 'BRICK'), bank, [flower]);
  assert.equal(onBrick(entrance), onBrick(opposite));
  const distant = score(origin, land(64, 0, 'MUD'), [{ ...flower, x: 64 }]);
  assert.equal(distant(land(66, 0, 'BRICK')), distant(opposite));
});

test('a completed scout across a sector boundary discounts that fork, preserving fresh exits and other goals', () => {
  const origin = land(0, 0, 'MUD');
  const visited = land(16.1, 0, 'BRICK'), fresh = land(-24, 0, 'BRICK');
  const past = { x: 15.9, z: 0, visits: 2 };
  past.sector = searchSector(past);
  assert.notEqual(past.sector, searchSector(visited));
  const choose = need => scout(origin, [visited, fresh], [land(-20, 0, 'MUD')],
    [{ prefab: 'flower_cave', x: 17, z: 0 }], [{ ...past, need }]).command.args.x;
  assert.equal(choose('lichen'), visited.x);
  assert.equal(choose('dropperweb'), fresh.x);
  assert.equal(scout(origin, [visited], [], [], [{ ...past, need: 'dropperweb' }]).command.args.x, visited.x);
});
