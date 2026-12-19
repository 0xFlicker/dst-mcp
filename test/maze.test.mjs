import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { mazeAdvice } from '../scripts/maze.mjs';

const world = { id: 'private', shard: 'caves' };
const brick = (x, z) => ({ x, z, terrain_type: 'BRICK', passable: true });
const gap = (x, z) => ({ x, z, terrain_type: 'IMPASSABLE', passable: false });
const view = (x, z, extra = {}) => ({ world, player: { x, z }, terrain: brick(x, z), ...extra });
const map = (coverage, nodes = []) => ({ world_key: JSON.stringify([world.id, world.shard]), coverage, nodes });

test('boxed spur at the W18 junction is pruned, through cells are distinguished from a walked return', () => {
  const o = view(492, 476, { structures: [{ x: 493.92, z: 490.61, prefab: 'dropperweb' }] });
  const known = map([
    brick(500, 476), gap(508, 476), gap(500, 468), gap(500, 484),
    brick(492, 484), brick(492, 492), brick(500, 492), brick(484, 492), gap(492, 468),
  ], [brick(484, 476)]);
  const r = mazeAdvice({ observation: o }, known);
  assert.deepEqual(r.junction.boxed, [{ toward: [500, 476], cells: 1 }]);
  assert.deepEqual(r.branches[0].through.map(c => c.at), [[492, 484], [492, 492]]);
  assert.equal(r.branches[0].through[1].web_seen, true);
  assert.equal(r.branches[0].ends, 'fork');
  assert.deepEqual(r.branches[0].next, [[500, 492], [484, 492]]);
  assert.equal(r.branches[1].through[0].state, 'walked');
  assert.ok(r.branches[1].through[0].unseen.includes('-x'));
});

test('pruning propagates around a bend but stops at missing or overhang-only evidence', () => {
  const o = view(4, 4);
  const cells = [brick(12, 4), brick(12, 12), gap(20, 4), gap(12, -4), gap(4, 12), gap(20, 12)];
  const open = mazeAdvice(o, map(cells));
  assert.deepEqual(open.branches[0].through[1].unseen, ['+z']);
  const rim = { ...gap(12, 16.5), passable: true };
  assert.equal(mazeAdvice(o, map([...cells, rim])).branches.length, 1);
  const closed = mazeAdvice(o, map([...cells, rim, gap(12, 20)]));
  assert.deepEqual(closed.junction.boxed, [{ toward: [12, 4], cells: 2 }]);
  assert.deepEqual(closed.branches, []);
});

test('negative coordinates use floor, and the W11 overhang belongs to the adjacent brick lane', () => {
  const foot = { ...gap(-345.16, -616.50), passable: true };
  const o = view(foot.x, foot.z, { terrain: foot, map_samples: [
    brick(-345.16, -615.9), brick(-353, -615), gap(-345, -619),
  ] });
  const r = mazeAdvice(o);
  assert.deepEqual(r.junction.at, [-348, -612]);
  assert.deepEqual(r.branches[0].through[0].at, [-356, -612]);
  assert.equal(r.branches[0].through[0].verify_gap, true);
  assert.equal(r.branches[0].through[0].web_seen, undefined);
});

test('a cardinal survey confirms a crossing, never a web-free landing or a new brick cell', () => {
  const ray = { x: 4, z: 4, to_x: 28, to_z: 4 };
  const o = view(2, 2, { map_samples: [{ ...brick(14, 2), web: true }], map_corridors: [ray] });
  const r = mazeAdvice(o);
  assert.equal(r.branches[0].through.length, 1);
  const step = r.branches[0].through[0];
  assert.ok(step.web_seen && step.surveyed_crossing);
  assert.ok(step.unseen.includes('+x'));
  for (const bad of [{ ...ray, to_z: 8 }, { ...ray, z: 0, to_z: 0 }]) {
    const s = mazeAdvice({ ...o, map_corridors: [bad] }).branches[0].through[0];
    assert.ok(s.verify_gap && !s.surveyed_crossing);
  }
});

test('a mixed exit retains four-unit detail instead of creating a path across void', () => {
  const known = map([brick(-390, -754), gap(-390, -762), brick(-386, -766)]);
  const r = mazeAdvice(view(-390, -746), known);
  assert.equal(r.branches[0].ends, 'check_4_unit_tiles');
  const exit = r.branches[0].through[0].transitions[0];
  assert.equal(exit.dir, '-z');
  assert.deepEqual(exit.tiles, [{ tile: [-390, -762], kind: 'void' }, { tile: [-386, -766], kind: 'brick' }]);
  const mixed = mazeAdvice(view(-386, -766), known);
  assert.equal(mixed.kind, 'check_4_unit_tiles');
  assert.deepEqual(mixed.branches, []);
});

test('at the W18 connector, show both observed brick tiles and the impassable sides', () => {
  const o = view(476.42, 459.5, { map_samples: [brick(482, 458), gap(478, 462), gap(478, 454)] });
  const r = mazeAdvice(o, map([], [brick(474, 458)]));
  assert.deepEqual(r.at, [478, 458]);
  assert.deepEqual(r.adjacent.map(c => c.kind), ['brick', 'brick', 'void', 'void']);
  assert.deepEqual(r.adjacent[0].tile, [482, 458]);
  assert.equal(r.adjacent[1].walked, true);
});

test('when both first cells are unwalked, prefer a fresh arm to a gap in the recorded trail', () => {
  const r = mazeAdvice(view(4, 4), map([brick(12, 4), brick(-4, 4), brick(-12, 4)], [brick(20, 4)]));
  assert.deepEqual(r.branches.map(b => b.through[0].at), [[-4, 4], [12, 4]]);
});

test('a loop terminates without assuming that every observed graph is a tree', () => {
  const r = mazeAdvice(view(4, 4), map([brick(12, 4), brick(12, 12), brick(4, 12)]));
  assert.ok(r.branches.every(b => b.ends === 'loop' && b.through.length === 3));
});

test('the CLI reads PowerShell snapshots, refuses cross-world joins and exports only derived facts', t => {
  const o = view(4, 4, { map_corridors: {}, structures: {} });
  assert.throws(() => mazeAdvice(o, { ...map([]), world_key: 'other' }), /observed cave world/);
  assert.throws(() => mazeAdvice({ ...o, world: { shard: 'surface' } }), /cave observation/);
  const dir = mkdtempSync(join(tmpdir(), 'maze-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const file = join(dir, 'observe.json'), nav = join(dir, 'map.json');
  writeFileSync(file, '\uFEFF' + JSON.stringify({ session: 'private', observation: o }), 'utf16le');
  writeFileSync(nav, JSON.stringify(map([{ ...brick(12, 4), target_id: 'private' }])));
  const json = execFileSync(process.execPath, [fileURLToPath(new URL('../scripts/maze.mjs', import.meta.url)), file, nav], { encoding: 'utf8' });
  assert.doesNotMatch(json, /private|session|target_id|world_key/);
  assert.deepEqual(JSON.parse(json).branches[0].through[0].at, [12, 4]);
});
