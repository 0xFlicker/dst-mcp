// Offline bearings only. The revealed map can establish the shape of a branch,
// but neither its centers nor a corridor survey certify web-free footsteps.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { worldNavigationKey } from '../src/navigation.mjs';

const directions = [['+x', 8, 0], ['-x', -8, 0], ['+z', 0, 8], ['-z', 0, -8]];
const list = v => Array.isArray(v) ? v : [];
const point = p => Number.isFinite(p?.x) && Number.isFinite(p?.z);
const center = v => Math.floor(v / 8) * 8 + 4;
const tileCenter = p => [Math.floor(p.x / 4) * 4 + 2, Math.floor(p.z / 4) * 4 + 2];
const key = (x, z) => `${center(x)},${center(z)}`;
const coords = c => [c.x, c.z];

// A survey ray confirms only passability, including overhang. Ignore diagonal
// entry segments and rays lying exactly on the side of a cell.
function crosses(ray, a, b) {
  const along = a.x === b.x ? 'z' : 'x', across = along === 'z' ? 'x' : 'z';
  const boundary = (a[along] + b[along]) / 2;
  return ray[across] === ray['to_' + across] && Math.abs(ray[across] - a[across]) < 4
    && (ray[along] - boundary) * (ray['to_' + along] - boundary) < 0;
}

function adjacentTiles(a, b) {
  for (const { tile: [x, z] } of a.tiles.values()) {
    if (b.tiles.has([x + (b.x - a.x) / 2, z + (b.z - a.z) / 2].join(','))) return true;
  }
  return false;
}

export function mazeAdvice(snapshot, map) {
  const o = snapshot.observation ?? snapshot;
  if (o.world?.shard !== 'caves' || !point(o.player)) throw new Error('Expected a cave observation with a player position.');
  if (map && (!map.world_key || map.world_key !== worldNavigationKey(o.world) || !Array.isArray(map.coverage)))
    throw new Error('Expected dst_map for the observed cave world.');

  // Inside the four-way maze, passages occupy aligned 2 x 2 groups of
  // four-unit tiles. Keep partial connectors at the entrance and exit separate.
  const cells = new Map();
  const foot = { ...o.terrain, x: o.player.x, z: o.player.z };
  for (const p of [...list(map?.coverage), ...list(map?.nodes), ...list(o.map_samples), foot]) {
    if (!point(p) || !p.terrain_type) continue;
    const k = key(p.x, p.z);
    if (!cells.has(k)) cells.set(k, { x: center(p.x), z: center(p.z), tiles: new Map(), links: [],
      unseen: [], transitions: [], boxed: [], size: 1 });
    const c = cells.get(k);
    const tile = tileCenter(p);
    const kind = /^BRICK(?:_GLOW)?$/.test(p.terrain_type) ? 'brick' : p.terrain_type === 'IMPASSABLE' ? 'void' : 'other';
    c.tiles.set(tile.join(','), { tile, kind });
    if (p.passable === false && kind === 'void') c.blocked = true;
    if (p.web) c.web = true;
  }
  const maze = [];
  for (const c of cells.values()) {
    const kinds = new Set([...c.tiles.values()].map(t => t.kind));
    if (kinds.size === 1 && kinds.has('brick')) {
      c.brick = true;
      maze.push(c);
    } else if (kinds.size > 1 || kinds.has('other')) c.transition = true;
  }
  for (const c of maze) {
    for (const [dir, dx, dz] of directions) {
      const next = cells.get(key(c.x + dx, c.z + dz));
      if (next?.brick) c.links.push(next);
      else if (next?.transition) c.transitions.push({ dir, tiles: [...next.tiles.values()] });
      else if (!next?.blocked) c.unseen.push(dir);
    }
  }
  // Wilson can slide half a unit outside the solid brick on a passable
  // overhang. Attribute that footfall to a unique nearby lane, never a gap.
  function lane(p) {
    const cell = cells.get(key(p.x, p.z));
    if (cell?.brick) return cell;
    if (p.terrain_type !== 'IMPASSABLE' || !p.passable) return;
    const nearby = maze.filter(c => Math.max(Math.abs(p.x - c.x), Math.abs(p.z - c.z)) <= 5);
    if (nearby.length === 1) return nearby[0];
  }
  for (const p of list(map?.nodes)) {
    const c = lane(p);
    if (c) c.walked = true;
  }
  for (const p of [...list(map?.structures), ...list(o.structures)]) {
    const c = cells.get(key(p.x, p.z));
    if (c && p.prefab === 'dropperweb') c.web = true;
  }
  const here = lane(foot);
  const notice = 'Estimated 8-unit bearings only. Verify the lit edge and webs locally. Unseen means missing evidence.';
  if (!here) {
    const [x, z] = tileCenter(foot);
    const walked = new Set(list(map?.nodes).map(p => tileCenter(p).join(',')));
    const adjacent = directions.map(([dir, dx, dz]) => {
      const tile = [x + dx / 2, z + dz / 2];
      const seen = cells.get(key(...tile))?.tiles.get(tile.join(','));
      return { dir, tile, kind: seen?.kind ?? 'unseen', ...(walked.has(tile.join(',')) && { walked: true }) };
    });
    return { notice, kind: 'check_4_unit_tiles', at: [x, z], adjacent, branches: [] };
  }

  // Peel boxed leaves toward the player. A missing side, an overhang alone
  // or an irregular connector keeps the branch open for further observation.
  const leaf = c => c !== here && c.links.length === 1 && !c.unseen.length && !c.transitions.length;
  const queue = maze.filter(leaf);
  for (const c of queue) {
    if (!leaf(c)) continue;
    const [parent] = c.links;
    parent.links = parent.links.filter(n => n !== c);
    parent.boxed.push({ toward: coords(c), cells: c.size });
    parent.size += c.size;
    if (leaf(parent)) queue.push(parent);
  }
  function describe(c) {
    return { at: coords(c), state: c === here ? 'current' : c.walked ? 'walked' : 'revealed',
      ...(c.web && { web_seen: true }), ...(c.unseen.length && { unseen: c.unseen }),
      ...(c.transitions.length && { transitions: c.transitions }), ...(c.boxed.length && { boxed: c.boxed }) };
  }
  const branches = here.links.map(first => {
    const through = [];
    let prev = here, c = first;
    while (c !== here) {
      const step = describe(c);
      if (list(o.map_corridors).some(ray => crosses(ray, prev, c))) step.surveyed_crossing = true;
      else if (!adjacentTiles(prev, c)) step.verify_gap = true;
      through.push(step);
      if (c.links.length !== 2) break;
      [prev, c] = [c, c.links.find(n => n !== prev)];
    }
    const next = c.links.filter(n => n !== prev).map(coords);
    const ends = c === here ? 'loop' : next.length ? 'fork' : c.transitions.length ? 'check_4_unit_tiles' : 'frontier';
    return { through, ends, next };
  });
  // Prefer a short approach to new terrain without discarding a walked
  // return to an unresolved fork. The Guardian bearing can point across void.
  const rank = b => {
    const i = b.through.findIndex(s => s.state === 'revealed');
    // Break ties over the 48-unit survey range. A single gap in the walked
    // trail is weaker evidence of a new arm than several consecutive cells.
    const fresh = b.through.slice(0, 6).filter(s => s.state === 'revealed');
    return [i < 0 ? cells.size : i, Number(b.ends !== 'check_4_unit_tiles'), -fresh.length,
      -fresh.filter(s => !s.verify_gap).length];
  };
  branches.sort((a, b) => {
    const other = rank(b);
    return rank(a).map((n, i) => n - other[i]).find(Boolean) ?? 0;
  });
  const kind = ['no_known_exit', 'single_branch', 'corridor'][branches.length] ?? 'fork';
  return { notice, kind, junction: describe(here), branches };
}

function readSnapshot(path) {
  const bytes = readFileSync(path);
  const encoding = bytes[0] === 255 && bytes[1] === 254 ? 'utf16le' : 'utf8';
  try { return JSON.parse(bytes.toString(encoding).replace(/^\uFEFF/, '')); }
  catch { throw new Error('Invalid snapshot JSON.'); }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [observe, map, extra] = process.argv.slice(2);
  if (!observe || extra || observe === '--help') {
    console.log('node scripts/maze.mjs <dst_observe.json> [dst_map.json]\nRead-only. Branches prefer nearby unwalked cells. Check 4-unit tiles at irregular connectors.');
    if (observe !== '--help') process.exitCode = 1;
  } else {
    const report = mazeAdvice(readSnapshot(observe), map && readSnapshot(map));
    console.log(JSON.stringify(report));
  }
}
