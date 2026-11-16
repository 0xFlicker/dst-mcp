import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GameBridge } from '../src/bridge.mjs';

const packet = (session, seq, lifecycle = 'in_game', results = []) => ({ session, seq, lifecycle, observation: {}, results });
test('a command is not successful until the mod confirms its outcome', () => {
  const b = new GameBridge();
  b.exchange(packet('a', 1));
  const job = b.command('harvest', { target_id: '12' });
  assert.equal(b.exchange(packet('a', 2)).command.id, job.id);
  assert.equal(b.action(job.id).status, 'running');
  b.exchange(packet('a', 3, 'in_game', [{ id: job.id, status: 'succeeded', result: { gained: 1 } }]));
  assert.equal(b.action(job.id).status, 'succeeded');
});
test('join completes only after the game actually reaches the next lifecycle', () => {
  const b = new GameBridge();
  b.exchange(packet('a', 1, 'frontend'));
  const job = b.command('join', { host: '127.0.0.1', port: 10999 });
  b.exchange(packet('a', 2, 'frontend', [{ id: job.id, status: 'succeeded', result: { connection_started: true } }]));
  assert.equal(b.action(job.id).status, 'connecting');
  b.exchange(packet('b', 1, 'loading'));
  assert.equal(b.action(job.id).status, 'connecting');
  b.exchange(packet('b', 2, 'character_select'));
  assert.equal(b.action(job.id).status, 'succeeded');
});
test('resuming a saved player keeps join pending until controls are ready', () => {
  const b = new GameBridge();
  b.exchange(packet('frontend', 1, 'frontend'));
  const job = b.command('join', { host: '127.0.0.1', port: 10999 });
  b.exchange(packet('frontend', 2, 'frontend', [{ id: job.id, status: 'succeeded', result: { connection_started: true } }]));
  b.exchange(packet('world', 1, 'in_game'));
  assert.equal(b.action(job.id).status, 'connecting', 'Missing readiness must not complete join.');
  const frame = ready => ({ lifecycle: 'in_game', player: { prefab: 'wilson', controls_enabled: ready } });
  b.exchange({ ...packet('world', 2), observation: frame(false) });
  assert.equal(b.snapshot().lifecycle, 'in_game', 'Controls do not change the world lifecycle.');
  assert.equal(b.action(job.id).status, 'connecting');
  assert.throws(() => b.command('equip', { item_id: 'axe' }), /still connecting/);
  b.exchange({ ...packet('world', 3), observation: { ...frame(true), observation_failed: true } });
  assert.equal(b.action(job.id).status, 'connecting', 'Failed observations cannot establish readiness.');
  b.exchange({ ...packet('world', 4), observation: frame(true) });
  assert.equal(b.action(job.id).status, 'succeeded');
  assert.deepEqual(b.action(job.id).result, { lifecycle: 'in_game' });
});

test('old-world commands cannot be delivered into a new world', () => {
  const b = new GameBridge();
  b.exchange(packet('a', 1));
  const job = b.command('harvest', { target_id: '12' });
  assert.equal(b.exchange(packet('b', 1)).command, null);
  assert.equal(b.action(job.id).status, 'failed');
  assert.throws(() => b.exchange(packet('a', 2)), /Stale/);
});
test('stale observations and duplicate results do not overwrite current state', () => {
  const b = new GameBridge();
  b.exchange(packet('a', 2));
  b.exchange(packet('a', 1, 'frontend'));
  assert.equal(b.snapshot().lifecycle, 'in_game');
});
test('joining an already active world cannot report a false success', () => {
  const b = new GameBridge();
  b.exchange(packet('a', 1));
  assert.throws(() => b.command('join', {}), /main menu/);
  b.exchange(packet('a', 2, 'frontend'));
  const job = b.command('join', {});
  b.exchange(packet('a', 3, 'in_game'));
  assert.notEqual(b.action(job.id).status, 'succeeded');
});
test('disconnects reject actions and expired work is never resent', () => {
  let time = 1000;
  const b = new GameBridge({ clock: () => time });
  b.exchange(packet('a', 1));
  const job = b.command('move_to', { x: 1, z: 2 });
  time += 46000;
  assert.equal(b.action(job.id).status, 'failed');
  assert.throws(() => b.command('harvest', { target_id: '12' }), /disconnected/);
  const stop = b.exchange(packet('a', 2)).command;
  assert.equal(stop.verb, 'stop', 'A timed out action must release real native controls on reconnect');
  assert.notEqual(stop.id, job.id);
});

test('stop cancels a disconnected direct action locally and is delivered on reconnect', () => {
  let time = 1000;
  const b = new GameBridge({ clock: () => time });
  b.exchange(packet('a', 1));
  const move = b.command('move_to', { x: 1, z: 2 });
  time += 6000;
  const stop = b.command('stop', {});
  assert.equal(b.action(move.id).status, 'cancelled');
  assert.equal(b.exchange(packet('a', 2)).command.id, stop.id);
});

test('native combat has time for a large-prey trial without extending ordinary actions', () => {
  let time = 1000;
  const b = new GameBridge({ clock: () => time });
  b.exchange(packet('a', 1));
  const attack = b.command('attack', { target_id: '12' });
  for (let seq = 2; seq <= 21; seq++) {
    time += 4000;
    b.exchange(packet('a', seq));
  }
  assert.equal(b.action(attack.id).status, 'running');
  time += 16000;
  assert.equal(b.action(attack.id).status, 'failed');
  assert.match(b.action(attack.id).error, /timed out/);
});
