import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createNavigation, observeNavigation, rememberedRoute, blockNavigationEdge } from '../src/navigation.mjs';

const frame = (x, z = 0, targets = []) => ({ lifecycle: 'in_game', player: { x, z }, targets });
const gold = { target_id: 'gold-rock', prefab: 'rock2', action: 'MINE', products: ['goldnugget'], x: -20, z: 0 };

test('terrain memory preserves revealed samples without projecting road labels onto nearby positions', () => {
  const initial = observeNavigation(createNavigation(), { ...frame(0), terrain: { x: 0, z: 0, tile: 4, road: true },
    exploration_points: [{ x: 0, z: 12, tile: 6, road: false }] });
  const next = observeNavigation(initial, { ...frame(2), terrain: { x: 2, z: 0, tile: 6, road: false },
    exploration_points: [{ x: 0, z: 12, tile: 6, road: false }] });
  assert.equal(next.nodes[0].road, true, 'Nearby nonroad ground cannot relabel the prior sample.');
  assert.equal(initial.nodes[0].tile, 4, 'Observation must not mutate prior snapshots.');
  assert.equal(next.frontiers[0].road, false);
  assert.equal(next.frontiers[0].tile, 6);
  const corrected = observeNavigation(next, { ...frame(0), terrain: { x: 0, z: 0, tile: 7, road: false } });
  assert.equal(corrected.nodes[0].tile, 7, 'The same visible location can change after ordinary turf work.');
});

test('a remembered resource routes over witnessed corners, never an inferred shortcut', () => {
  let memory = observeNavigation(createNavigation(), frame(0, 0, [gold]));
  const anchor = memory.resources[0].anchor;
  for (const [x, z] of [[4, 0], [8, 0], [8, 4], [8, 8]]) memory = observeNavigation(memory, frame(x, z));
  assert.deepEqual(rememberedRoute(memory, { x: 8, z: 8 }, anchor), { x: 8, z: 4, anchor, edge: '4:5' });
  assert.equal(memory.resources[0].target_id, 'gold-rock', 'Old target IDs are hints only.');
  assert.equal(memory.resources.length, 1);
  const blocked = blockNavigationEdge(memory, rememberedRoute(memory, { x: 8, z: 8 }, anchor));
  assert.equal(rememberedRoute(blocked, { x: 8, z: 8 }, anchor), null);
  assert.equal(memory.edges.length, 4, 'Update must not mutate the previous snapshot.');
});

test('missing nearby resources expire, distant unseen resources survive, and new IDs replace sightings', () => {
  let memory = observeNavigation(createNavigation(), frame(0, 0, [gold]));
  memory = observeNavigation(memory, frame(4));
  assert.equal(memory.resources.length, 1);
  memory = observeNavigation(memory, frame(-20));
  assert.equal(memory.resources.length, 0);
  memory = observeNavigation(memory, frame(-20, 0, [{ ...gold, target_id: 'new-rock' }]));
  assert.deepEqual(memory.resources.map(item => item.target_id), ['new-rock']);
});

test('unobserved position jumps do not connect islands of remembered terrain', () => {
  let memory = observeNavigation(createNavigation(), frame(0, 0, [gold]));
  const anchor = memory.resources[0].anchor;
  memory = observeNavigation(memory, frame(100));
  assert.equal(memory.edges.length, 0);
  assert.equal(rememberedRoute(memory, { x: 100, z: 0 }, anchor), null);
});

test('spatial memory bounds storage while continuing to record new terrain', () => {
  let memory = createNavigation();
  for (let index = 0; index < 1100; index += 1) {
    memory = observeNavigation(memory, frame(index * 4, 0, [{ ...gold, target_id: String(index), x: index * 4 - 20 }]));
  }
  assert.equal(memory.nodes.length, 1024);
  assert.equal(memory.resources.length, 512);
  assert.equal(memory.edges.length, 1023);
  assert.equal(memory.nodes.at(-1).x, 4396);
  assert.ok(memory.resources.every(resource => memory.nodes.some(node => node.id === resource.anchor)));
});

test('unvisited directions retain their observer anchor, expire when walked or no longer passable', () => {
  let memory = observeNavigation(createNavigation(), { ...frame(0), exploration_points: [{ x: 0, z: 12 }] });
  const anchor = memory.frontiers[0].anchor;
  for (let x = 4; x <= 20; x += 4) memory = observeNavigation(memory, frame(x));
  assert.deepEqual(memory.frontiers, [{ x: 0, z: 12, anchor }]);
  assert.deepEqual(rememberedRoute(memory, { x: 20, z: 0 }, anchor), { x: 16, z: 0, anchor, edge: '5:6' });
  memory = observeNavigation(memory, frame(0));
  assert.equal(memory.frontiers.length, 0, 'Revisiting its observer with no matching local hint invalidates the frontier.');
  memory = observeNavigation(memory, { ...frame(0), exploration_points: [{ x: 0, z: 12 }] });
  assert.equal(memory.frontiers.length, 1);
  memory = observeNavigation(memory, frame(0, 8));
  assert.equal(memory.frontiers.length, 0, 'Walked terrain is no longer a frontier.');
});

test('a missing far resource is suppressed when its observation position is revisited', () => {
  let memory = observeNavigation(createNavigation(), frame(0, 0, [{ ...gold, x: 30 }]));
  for (let x = -4; x >= -20; x -= 4) memory = observeNavigation(memory, frame(x));
  assert.equal(memory.resources.length, 1);
  for (let x = -16; x <= 0; x += 4) memory = observeNavigation(memory, frame(x));
  assert.equal(memory.resources.length, 0, 'A failed lookout must not keep attracting return trips.');
  memory = observeNavigation(memory, frame(-4));
  assert.equal(memory.resources.length, 0);
  memory = observeNavigation(memory, frame(0, 0, [{ ...gold, x: 30 }]));
  assert.equal(memory.resources.length, 1, 'Fresh sighting can restore the hint; suppression does not claim destruction.');
});
