import { tileOrigin } from './navigation.mjs';

// Revealed Labyrinth passages group the game's four-unit tiles into eight-unit
// cells. Keep barricades, holes and irregular entrances out of the lane graph.
export const directions = [['+x', 8, 0], ['-x', -8, 0], ['+z', 0, 8], ['-z', 0, -8]];
const list = v => Array.isArray(v) ? v : [];
const point = p => Number.isFinite(p?.x) && Number.isFinite(p?.z);
const brick = p => /^BRICK(?:_GLOW)?$/.test(p.terrain_type);
export const guardianOnApproach = o => o.world?.shard === 'caves' && list(o.mobs).some(m =>
  m.prefab === 'minotaur' && m.target_id && m.dead === false && m.guardian_approach === true);

export function guardianContact(o) {
  if (o?.world?.shard !== 'caves') return null;
  const mob = list(o.mobs).find(m => m.prefab === 'minotaur' && m.target_id != null && m.dead === false);
  if (!mob) return null;
  return {
    sighted: true,
    on_approach: mob.guardian_approach === true,
    target_id: String(mob.target_id),
    ...(point(mob) ? { x: mob.x, z: mob.z } : {}),
    ...(point(mob) && point(o.player) ? { distance: Math.round(Math.hypot(mob.x - o.player.x, mob.z - o.player.z) * 10) / 10 } : {}),
  };
}

/**
 * Confirm genuine Labyrinth contact without falling for the raw-BRICK trap
 * (Military/Sacred/Residential/Atrium Ruins contain BRICK on 100% of worlds).
 * Requires either a witnessed minotaur/minotaurchest OR void-bounded revealed
 * maze brick corridors paired with dropperweb / brick-lane web evidence.
 */
export function confirmedLabyrinthContact(o, map) {
  if (o?.world?.shard !== 'caves' || !point(o.player)) return null;
  const ag = guardianContact(o);
  if (ag) {
    return {
      confirmed: true,
      source: 'guardian',
      x: ag.x ?? o.player.x,
      z: ag.z ?? o.player.z,
      on_lane: false,
      ready_for_labyrinth_task: true,
      guardian_sighted: ag,
    };
  }
  const chest = [...list(o.structures), ...list(o.targets), ...list(o.watched_pois)]
    .find(e => e.prefab === 'minotaurchest' && point(e));
  if (chest) {
    return {
      confirmed: true,
      source: 'chest',
      x: chest.x,
      z: chest.z,
      on_lane: false,
      ready_for_labyrinth_task: true,
    };
  }
  const grid = revealedMaze(o, map);
  if (!grid.maze.length) return null;
  const voidSides = c => directions.filter(([, dx, dz]) => {
    const nbr = grid.cells.get(grid.key(c.x + dx, c.z + dz));
    return nbr?.blocked === true;
  }).length;
  const voidEdgeCells = grid.maze.filter(c => voidSides(c) >= 1);
  if (!voidEdgeCells.length) return null;
  const corridorCells = voidEdgeCells.filter(c => voidSides(c) >= 2);
  const dropperwebs = [
    ...list(o.structures),
    ...list(o.targets),
    ...list(o.watched_pois),
    ...list(map?.structures),
  ].filter(s => s.prefab === 'dropperweb' && point(s));
  const nearDropperCell = voidEdgeCells.find(c => dropperwebs.some(dw => Math.hypot(dw.x - c.x, dw.z - c.z) <= 24));
  const webbedVoidCell = voidEdgeCells.find(c => c.web === true || c.hazards.size > 0);
  const anchor = nearDropperCell ?? webbedVoidCell;
  if (!anchor) return null;
  return {
    confirmed: true,
    source: nearDropperCell ? 'corridor_dropperweb' : 'corridor_web',
    x: anchor.x,
    z: anchor.z,
    on_lane: Boolean(grid.here),
    corridor_cells: corridorCells.length,
    void_edge_cells: voidEdgeCells.length,
    ready_for_labyrinth_task: true,
  };
}

function mazeGrid(foot, samples) {
  const origin = tileOrigin(foot);
  const tileCenter = p => [Math.floor((p.x - origin.x) / 4) * 4 + origin.x + 2,
    Math.floor((p.z - origin.z) / 4) * 4 + origin.z + 2];
  // A passage spans two tiles. The boundary between a brick and a void
  // fixes which pair belongs together. Count each nearby seam once, and
  // fit each axis separately so another room cannot set the lane grid.
  const tiles = new Map();
  for (const p of samples) {
    if (!point(p) || !p.terrain_type || Math.hypot(p.x-foot.x,p.z-foot.z) > 48) continue;
    const [x, z] = tileCenter(p);
    tiles.set([x,z].join(','), { x,z, terrain_type: p.terrain_type });
  }
  const seams = { x: [0,0], z: [0,0] };
  for (const p of tiles.values()) {
    if (!brick(p)) continue;
    for (const [,dx,dz] of directions) {
      if (tiles.get([p.x+dx/2,p.z+dz/2].join(','))?.terrain_type !== 'IMPASSABLE') continue;
      const axis = dx ? 'x' : 'z';
      const boundary = p[axis] + (dx || dz) / 4;
      seams[axis][Math.abs((boundary - origin[axis]) / 4) % 2]++;
    }
  }
  const center = (v, axis) => {
    const [even, odd] = seams[axis];
    const offset = origin[axis] + (odd > even ? 4 : 0);
    return Math.floor((v - offset) / 8) * 8 + offset + 4;
  };
  const key = (x, z) => `${center(x, 'x')},${center(z, 'z')}`;
  return { tileCenter, center, key };
}

export function revealedMaze(o, map) {
  // Inside the four-way maze, passages occupy aligned 2 x 2 groups of
  // four-unit tiles. Keep partial connectors at the entrance and exit separate.
  const cells = new Map();
  const foot = { ...o.terrain, x: o.player.x, z: o.player.z };
  const history = [...list(map?.coverage), ...list(map?.nodes)];
  const samples = [...history, ...list(o.map_samples), foot];
  const { key, center, tileCenter } = mazeGrid(foot, samples);
  for (const [i, p] of samples.entries()) {
    if (!point(p) || !p.terrain_type) continue;
    const k = key(p.x, p.z);
    if (!cells.has(k)) cells.set(k, { x: center(p.x,'x'), z: center(p.z,'z'), tiles: new Map(), hazards: new Set(), links: [],
      unseen: [], transitions: [], boxed: [], size: 1 });
    const c = cells.get(k);
    const tile = tileCenter(p);
    const kind = brick(p) ? 'brick' : p.terrain_type === 'IMPASSABLE' ? 'void' : p.terrain_type === 'MUD' ? 'mud' : 'other';
    // A dark sample cannot clear another sample's visible web. A previous
    // walk is evidence of terrain only, never evidence of current creep.
    const k4 = tile.join(',');
    const web = i < history.length ? undefined : c.hazards.has(k4) || (p.web ?? c.tiles.get(k4)?.web);
    c.tiles.set(k4, { tile, kind, ...(web != null && { web }) });
    if (p.passable === false && kind === 'void') c.blocked = true;
    if (web) c.hazards.add(k4);
    if (p.web) c.web = true;
  }
  const maze = [];
  for (const c of cells.values()) {
    const kinds = new Set([...c.tiles.values()].map(t => t.kind));
    if (kinds.size === 1 && kinds.has('brick')) {
      c.brick = true;
      maze.push(c);
    } else if (kinds.size > 1 || !kinds.has('void')) c.transition = true;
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
    const t = cells.get(key(p.x,p.z))?.tiles.get(tileCenter(p).join(','));
    if (t) t.walked = true;
  }
  for (const p of [...list(map?.structures), ...list(o.structures)]) {
    const c = cells.get(key(p.x, p.z));
    if (!c || p.prefab !== 'dropperweb') continue;
    c.web = true;
    // A den can be off center. Its footprint is determined by tile
    // centers, including those on the other side of an eight-unit seam.
    const [x, z] = tileCenter(p);
    for (const u of [x-4, x, x+4]) for (const v of [z-4, z, z+4]) {
      if (Math.hypot(p.x-u, p.z-v) > 5) continue;
      const lane = cells.get(key(u,v));
      if (lane) lane.hazards.add([u,v].join(','));
    }
  }
  const here = lane(foot);
  return { cells, maze, here, foot, key, center, tileCenter };
}

const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const nearCell = (p, c) => Math.max(Math.abs(p.x - c.x), Math.abs(p.z - c.z)) <= 4.9;
function inLane(p, c) {
  return nearCell(p, c) && Math.min(Math.abs(p.x - c.x), Math.abs(p.z - c.z)) <= 2.9;
}

// A native cave lip runs about one unit beyond the brick. Inside a
// corner two banks support a wider diagonal. Leave a margin for steering.
function supported({ cells, key, center }, x, z, route, margin) {
  const h = center(x,'x'), v = center(z,'z');
  const dx = 4 - Math.abs(x - h), dz = 4 - Math.abs(z - v);
  const u = h + Math.sign(x - h) * 8, w = v + Math.sign(z - v) * 8;
  const brick = (x, z) => {
    const c = cells.get(key(x, z));
    return c?.brick && (!route || route.includes(c));
  };
  const sideX = brick(u, v), sideZ = brick(h, w);
  return sideX && dx <= 1 - margin || sideZ && dz <= 1 - margin
    || sideX && sideZ && dx + dz <= 3 - margin || dx + dz <= 1 - margin && brick(u, w);
}

// Search back from the requested lane. At a turn two cells can support the
// same footfall on the lip. Prefer the support leading to the destination.
function approach({ cells, key, foot }, target) {
  const end = cells.get(key(target.x, target.z));
  if (!end?.brick) return [];
  const queue = [end], onward = new Map([[end, null]]);
  for (const cell of queue) {
    if (nearCell(foot, cell) || (foot.overhang &&
      Math.max(Math.abs(foot.x-cell.x), Math.abs(foot.z-cell.z)) <= 5)) {
      const route = [];
      for (let c = cell; c && route.length < 5; c = onward.get(c)) route.push(c);
      return route;
    }
    for (const n of cell.links) {
      if (onward.has(n)) continue;
      onward.set(n, cell);
      queue.push(n);
    }
  }
  return [];
}

// A clipped corner has three witnessed bricks and one witnessed void.
// Two perpendicular corners are a bearing for the narrow exit. Missing
// samples, the straight entrance and ordinary webs cannot create this cue.
function clipped(tiles) {
  return tiles.filter(t => t.kind === 'brick').length === 3 && tiles.some(t => t.kind === 'void');
}

function clippedCorners(cell) {
  return cell.transitions.filter(({ tiles }) => clipped(tiles)).map(t => t.dir);
}

// A passage can shrink to one dry tile and turn before it widens again.
// The paired voids distinguish its mouth from a diagonal glimpse of brick.
// Only scout the approach. Each tile beyond it still needs a fresh check.
function narrowTurn({ cells, key }, cell) {
  if (cell.links.length !== 1 || !cell.transitions.length) return false;
  for (const [dir,dx,dz] of directions) {
    if (!cell.transitions.some(t => t.dir === dir)) continue;
    for (const sign of [-1,1]) {
      const tile = (ahead,side) => {
        const x = cell.x + (ahead*dx - sign*side*dz)/8;
        const z = cell.z + (ahead*dz + sign*side*dx)/8;
        return cells.get(key(x,z))?.tiles.get([x,z].join(','));
      };
      const mouth = tile(6,2), next = tile(10,2);
      if (mouth?.kind !== 'brick' || mouth.walked || tile(2,2)?.kind !== 'brick'
        || tile(6,-2)?.kind !== 'void' || tile(6,6)?.kind !== 'void') continue;
      if (next && (next.kind !== 'brick' || next.walked)) continue;
      // A second bank straight ahead is handled by narrowBridge.
      if (tile(14,-2)?.kind === 'brick') continue;
      if (![mouth,next].some(t => t && cells.get(key(...t.tile)).hazards.has(t.tile.join(',')))) return true;
    }
  }
  return false;
}

function exitCue(grid) {
  const { maze, here, foot, cells } = grid;
  // The far bank of a single-width crossing can be an isolated lane.
  // Require the actual walk along its lip as well as the muddy border.
  if (here && !here.links.length
    && here.transitions.some(({tiles}) => tiles.some(t => t.kind === 'void' && t.walked) && tiles.some(t => t.kind === 'brick'))
    && here.transitions.some(({tiles}) => tiles.some(t => t.kind === 'mud'))) return 'border';
  if (maze.some(c => {
    if (here ? c !== here : !c.walked || distance(foot,c) > 40) return false;
    const corners = clippedCorners(c);
    return corners.some(d => d.endsWith('x')) && corners.some(d => d.endsWith('z'));
  })) return 'bend';
  // The Guardian room can also border a single clipped corner at
  // the end of a regular passage. In this case insist on a whole
  // path of unwalked bricks to the mud before leaving the lane.
  const nearby = [...cells.values()].filter(c => c.transition && distance(foot,c) <= 36);
  if (nearby.some(c => clipped([...c.tiles.values()]))
    && nearby.some(c => [...c.tiles.values()].some(t => t.kind === 'mud'))) return 'border';
  if (here && narrowTurn(grid,here)) return 'neck';
  if (!here && !foot.overhang) {
    const [x,z] = grid.tileCenter(foot);
    const at = (u,v) => cells.get(grid.key(u,v))?.tiles.get([u,v].join(','));
    // Keep walking through a single-width section after leaving the last
    // full lane. Never reverse solely because the next bend is still dark.
    if (directions.some(([,dx,dz]) => at(x-dx/2,z-dz/2)?.walked
      && at(x+dz/2,z+dx/2)?.kind === 'void' && at(x-dz/2,z-dx/2)?.kind === 'void'
      && at(x+dx/2,z+dz/2)?.kind === 'brick')) return 'neck';
  }
}

// The entrance can be only one tile wide. A mixed cell cannot be treated
// as a lane, but its individually observed bricks can lead to the first
// regular lane. Never fill the other half or step over an unseen tile.
function connectorStep({ cells, key, foot, tileCenter }, goal, failures, exiting = false) {
  const end = goal && cells.get(key(goal.x, goal.z));
  const tile = (x, z) => {
    const c = cells.get(key(x, z)), id = [x, z].join(',');
    const sample = c?.tiles.get(id);
    if (sample?.kind === 'brick' && !c.hazards.has(id)) return sample;
  };
  const start = tile(...tileCenter(foot));
  const finish = goal && tile(...tileCenter(goal));
  if (goal && !end?.brick && !finish) return;
  if (start && start === finish) return { status: 'succeeded', reason: 'Reached the requested connector brick on clear footing.' };
  const queue = [], seen = new Set();
  let onward, best = -Infinity;
  function visit(x, z, first, steps = 1) {
    const t = tile(x, z);
    if (!t || seen.has(t)) return;
    if (exiting && (t.walked || steps > 10)) return;
    const landing = first ?? { x, z };
    if (!first && failures.some(m => distance(m, landing) < 0.5)) return;
    seen.add(t);
    queue.push({ x, z, t, first: landing, steps });
  }
  const [x, z] = tileCenter(foot);
  if (start) seen.add(start);
  for (const [,dx,dz] of directions) {
    const u = x + dx / 2, v = z + dz / 2;
    if (start || (foot.overhang && Math.max(Math.abs(u-foot.x), Math.abs(v-foot.z)) <= 2.9)) visit(u, v);
  }
  const walk = first => ({ status: 'running', command: { verb: 'move_to', args: { ...first, avoid_webs: true } },
    reason: exiting === 'neck' ? 'Follow the dry single-width passage to its turn.'
      : exiting ? 'Follow observed connector bricks toward the mud border.' : 'Follow the observed four-unit connector to the next brick.' });
  for (const { x, z, first, t, steps } of queue) {
    const cell = cells.get(key(x, z));
    if (exiting) {
      // The border itself is often visible before the Guardian. Look
      // along it, but click just the next observed brick. Never cross mud.
      const border = directions.some(([,dx,dz]) => {
        const a = x + dx/2, b = z + dz/2;
        return cells.get(key(a,b))?.tiles.get([a,b].join(','))?.kind === 'mud';
      });
      if (border || (exiting !== 'border' && cell.transition)) {
        const score = (border ? 64 : 0) + distance(foot,{x,z}) - steps;
        if (score > best) { best = score; onward = first; }
      }
    } else if (goal ? t === finish || (end.brick && cell === end) : cell.brick && cell.links.length) {
      return walk(first);
    } else if (!goal && start && !t.walked && t.web === false && steps <= 6) {
      // On a narrow entrance the first few bricks can be all we see.
      // Approach a survey gap or a turn toward the next connector, never
      // retreat to an old footfall on the incoming causeway.
      const landing = tile(first.x,first.z);
      if (!landing.walked && landing.web === false && directions.some(([,dx,dz]) => {
        const a = x + dx/2, b = z + dz/2, c = cells.get(key(a,b));
        const next = tile(a,b);
        return cell.brick ? !c?.tiles.has([a,b].join(',')) || (c.transition && next && !next.walked)
          : next && !next.walked && next.web == null;
      })) {
        const score = (cell.brick ? 32 : 0) + distance(foot,{x,z}) - steps;
        if (score > best) { best = score; onward = first; }
      }
    }
    for (const [,dx,dz] of directions) visit(x + dx / 2, z + dz / 2, first, steps + 1);
  }
  if (onward) return walk(onward);
}

// The terrain can be visible before the den. Use the shape alone to
// approach the starting lane. Reserve the edge walk for a confirmed web.
function narrowBridge({cells,key}, c, requireWeb = false) {
  if (!c?.brick || !c.transitions.length) return;
  for (const [dir,dx,dz] of directions) {
    const next = c.transitions.find(t => t.dir === dir);
    if (!next || next.tiles.length !== 4) continue;
    for (const sign of [-1,1]) {
      const u = dx/8, v = dz/8, nx = -v*sign, nz = u*sign;
      const tile = (forward,side) => {
        const x = c.x+forward*u+side*nx, z = c.z+forward*v+side*nz;
        return cells.get(key(x,z))?.tiles.get([x,z].join(','));
      };
      const base = tile(2,-2), side = tile(2,2);
      if (!base || !side || [base,side].some(t => c.hazards.has(t.tile.join(',')))) continue;
      const bridge = cells.get(key(c.x+dx,c.z+dz));
      if ([6,10].every(d => {
        const t = tile(d,-2);
        return t?.kind === 'brick' && (!requireWeb || bridge.hazards.has(t.tile.join(',')))
          && tile(d,2)?.kind === 'void' && tile(d,-6)?.kind === 'void';
      }) && [-2,2].every(n => {
        const t = tile(14,n);
        return t?.kind === 'brick' && !t.walked;
      })) return {base,side,far:cells.get(key(c.x+2*dx,c.z+2*dz))};
    }
  }
}

// A den can cover the passage immediately after a one-tile entrance.
// Find the inside corner between a dry approach and the exposed face
// of the den. Trace the witnessed boundary, never bridge a missing tile.
function connectorBank(grid, failures) {
  const { cells, key, tileCenter, foot, here } = grid;
  const tile = (x,z) => cells.get(key(x,z))?.tiles.get([x,z].join(','));
  const web = (x,z) => cells.get(key(x,z))?.hazards.has([x,z].join(','));
  const at = tile(...tileCenter(foot));
  const failed = p => failures.some(m => distance(m,p) < 0.5);
  for (const c of cells.values()) {
    if (distance(foot,c) > 28) continue;
    const bridge = narrowBridge(grid,c,true);
    if (!c.transition && !bridge) continue;
    for (const base of c.tiles.values()) {
      if (bridge && bridge.base !== base) continue;
      const [x,z] = base.tile;
      if (base.kind !== 'brick' || web(x,z)) continue;
      for (const [,dx,dz] of directions) for (const sign of [-1,1]) {
        const u = dx/8, v = dz/8, nx = -v*sign, nz = u*sign;
        const side = tile(x+4*nx,z+4*nz);
        if (bridge && bridge.side !== side) continue;
        if (side?.kind !== 'brick' || web(...side.tile) || !web(x+4*u,z+4*v)) continue;
        const faces = [];
        let a = x+4*u, b = z+4*v, h = nx, k = nz, f = u, g = v;
        while (faces.length < 8 && tile(a,b)?.kind === 'brick' && tile(a+4*h,b+4*k)?.kind === 'void') {
          const face = { x:a+2*h, z:b+2*k, h,k,f,g };
          faces.push(face);
          const cell = cells.get(key(a,b));
          if (cell.brick && cell.links.length && !web(a,b)) break;
          const p = a+4*f, q = b+4*g;
          const front = tile(p,q)?.kind, outer = tile(p+4*h,q+4*k)?.kind;
          if (front === 'brick' && outer === 'void') {
            a = p; b = q;
          } else if (front === 'void' && outer === 'void') {
            face.tip = true;
            [h,k,f,g] = [f,g,-h,-k];
          } else if (front === 'brick' && outer === 'brick') {
            a = p+4*h; b = q+4*k;
            [h,k,f,g] = [-f,-g,h,k];
          } else break;
        }
        if (faces.length < 2 || faces[1].h !== nx || faces[1].k !== nz) continue;
        if (bridge && here === c && at !== base && at !== side && side.web === false
          && key(foot.x,foot.z) !== key(x+4*u,z+4*v)) {
          const landing = { x:side.tile[0], z:side.tile[1] };
          if (distance(foot,landing) <= 6 && !failed(landing))
            return { status:'running', command:{verb:'move_to',args:{...landing,avoid_webs:true}},
              reason:'Return to dry brick beside the narrow webbed crossing.' };
        }
        if (!foot.overhang) {
          if ((at !== base && at !== side) || base.web !== false || side.web !== false) continue;
          const corner = { x:x+2*(nx+u), z:z+2*(nz+v) };
          const stage = { x:corner.x+1.25*nx-u, z:corner.z+1.25*nz-v };
          const start = { x:corner.x+nx+1.25*u, z:corner.z+nz+1.25*v };
          const landing = at === side && distance(foot,stage) < 1.05 ? start : stage;
          if (!failed(landing)) return { status:'running', command:{verb:'move_to',args:{...landing,avoid_webs:true}},
            reason:'Line up beside the web on the dry corner.' };
        } else if (base.walked || side.walked) {
          const leg = alongBank(foot, faces);
          if (leg && !failed(leg) && tile(...tileCenter({x:leg.void_x,z:leg.void_z}))?.kind === 'void')
            return { status:'running', command:{verb:'follow_cave_edge',args:leg},
            reason:'Follow the observed outer edge of the web.' };
        }
      }
    }
  }
}

function alongBank(foot, faces) {
  // Find the current face again after each native landing. At the tip
  // switch to the next normal before sliding around the outside corner.
  const index = faces.findLastIndex(({x,z,h,k,f,g}, i) => {
    const gap = (foot.x-x)*h + (foot.z-z)*k;
    return gap >= (faces[i-1]?.tip ? -0.85 : -0.46) && gap <= 1.15
      && Math.abs((foot.x-x)*f+(foot.z-z)*g) <= 2.65;
  });
  if (index < 0) return;
  const {h,k,f,g} = faces[index];
  let leg;
  for (const e of faces.slice(index)) {
    if (e.h*h + e.k*k < 0) break;
    const end = { x:e.x + 0.4*e.h + (e.tip ? 1.8*e.f : 0), z:e.z + 0.4*e.k + (e.tip ? 1.8*e.g : 0) };
    const d = distance(foot,end), along = (end.x-foot.x)*f + (end.z-foot.z)*g;
    if (d > 7.1) break;
    if (d >= 1.1 && along >= 0.4*d) leg = { ...end, void_x:foot.x+2.25*h, void_z:foot.z+2.25*k };
    if (e.tip) break;
  }
  return leg;
}

// A walked, single-tile causeway with mud behind it gives a bearing into
// the maze. At the first forks favor depth over skirting the entrance wall.
// Retire this prior once we have moved a few passages away from the neck.
function inwardBearing({ cells, key, foot }) {
  const at = (x,z) => cells.get(key(x,z))?.tiles.get([x,z].join(','))?.kind;
  for (const c of cells.values()) {
    if (!c.transition || distance(c,foot) > 40) continue;
    for (const { tile: [x,z], kind, walked } of c.tiles.values()) {
      if (!walked || kind !== 'brick') continue;
      for (const [,u,v] of directions) {
        const h = u / 2, k = v / 2;
        if (at(x+h,z+k) !== 'brick' || at(x-h,z-k) !== 'brick'
          || at(x+k,z-h) !== 'void' || at(x-k,z+h) !== 'void') continue;
        if ([2,3].some(n => [1,-1].some(s => at(x-n*h+s*k,z-n*k-s*h) === 'mud')))
          return { x: x + 6*u, z: z + 6*v };
      }
    }
  }
}

// Survey from the current passage, not from the nearest bit of brick across
// a chasm. A fully seen dead end has no frontier, even if it is unwalked.
// Rerank after each landing so an arm can close before the next web.
export function mazeFrontiers(grid, observation, mapPrediction = null) {
  const { cells, here, foot, key } = grid;
  if (!here) return [];
  const graves = list(observation.structures).filter(s => point(s) && ['gravestone','mound'].includes(s.prefab));
  const guardian = list(observation.mobs).find(m => point(m) && m.prefab === 'minotaur' && m.dead === false);
  const clue = guardian ?? list(observation.medallion_markers).find(point) ?? (graves.length >= 2 ? graves[0] : null);
  const bearing = !clue && inwardBearing(grid);
  const pred = mapPrediction?.prediction ?? mapPrediction;
  const agPeak = !clue && !bearing && point(pred?.peaks?.[0]) ? pred.peaks[0]
    : (!clue && !bearing && point(pred?.ranked_frontiers?.[0]?.target_peak_world) ? pred.ranked_frontiers[0].target_peak_world : null);
  const remaining = p => Math.abs(p.x-bearing.x) + Math.abs(p.z-bearing.z);
  const seen = new Set([here]), queue = [{ cell: here, cost: 0 }];
  const candidates = [];
  for (const { cell, cost } of queue) {
    for (const n of cell.links) {
      if (seen.has(n)) continue;
      seen.add(n);
      // A new den must not turn Wilson back through walked junctions
      // while there is still an unexplored front on this arm.
      queue.push({ cell: n, cost: cost + 1 + (n.hazards.size ? 2 : 0) + (n.walked ? 3 : 0) });
    }
  }
  for (const { cell, cost } of queue) {
    if (cell.walked || inLane(foot, cell)) continue;
    const open = directions.filter(([,dx,dz]) => !cells.has(key(cell.x + dx, cell.z + dz))).length;
    const nearer = clue && distance(cell, clue) + 4 < distance(foot, clue);
    const sameLane = guardian && cells.get(key(guardian.x,guardian.z)) === cell;
    const corners = clippedCorners(cell).length || Number(narrowTurn(grid, cell));
    // An ordinary shortcut between two reachable lanes can have the
    // same outline. Prefer a crossing only if it leads off this graph.
    const bridge = narrowBridge(grid,cell);
    const crossing = bridge && !bridge.far.walked && !seen.has(bridge.far);
    if (!open && !corners && !crossing && !(nearer && (sameLane || cell.transitions.length))) continue;
    // A broad gap helps break ties, but should not buy a long detour
    // when a nearer fork still has a single unsurveyed side.
    // Graves and a medallion icon can guide travel but cannot finish the run.
    const mapBias = agPeak ? Math.max(-4, Math.min(4, (distance(cell, agPeak) - distance(foot, agPeak)) / 24)) : 0;
    const score = cost - 0.5 * open + (clue ? (distance(cell,clue) - distance(foot,clue)) / 6
      : crossing ? -14 : corners ? -12 - corners : bearing ? Math.max(-8, Math.min(8, (remaining(cell)-remaining(foot))/4)) : mapBias);
    candidates.push({ x: cell.x, z: cell.z, score });
  }
  return candidates.sort((a,b) => a.score-b.score).map(({x,z}) => ({x,z}));
}

// Paths through the center of a webbed tile are unavailable. Sample the
// exposed sides separately, including tips and the two approaches to a bend.
// All movement still goes through the native visibility and landing checks.
function footing(grid, route) {
  const { cells, key, foot } = grid;
  const start = { x: foot.x, z: foot.z, sides: [] }, points = [start];
  const voidAt = (x, z) => {
    const c = cells.get(key(x, z));
    return c && !c.brick && !c.transition;
  };
  for (const c of route) {
    for (const dx of [-2, 2]) for (const dz of [-2, 2]) {
      const x = c.x + dx, z = c.z + dz;
      if (!c.hazards.has([x,z].join(','))) points.push({ x, z, sides: [] });
    }
    const edges = [];
    for (const [,dx,dz] of directions) {
      if (!voidAt(c.x + dx, c.z + dz)) continue;
      const side = { x: dx / 8, z: dz / 8 };
      const x = c.x + dx / 2, z = c.z + dz / 2;
      const gap = (x - start.x) * side.x + (z - start.z) * side.z;
      const offset = (x - start.x) * side.z - (z - start.z) * side.x;
      const tip = foot.overhang && Math.abs(offset) > 4;
      if (gap >= -0.9 && gap <= (tip ? 0.8 : 0.46) && Math.abs(offset) <= 4.65
        && voidAt(start.x + side.x * 1.5, start.z + side.z * 1.5)
        && !supported(grid, start.x + side.x * 1.5, start.z + side.z * 1.5, null, -0.01)) start.sides.push(side);
      for (const t of [-2, 0, 2]) points.push({ x: x + side.x * 0.4 - side.z * t,
        z: z + side.z * 0.4 + side.x * t, sides: [side] });
      for (const prev of edges) {
        if (prev.x * side.x + prev.z * side.z !== 0) continue;
        // Stop on the current face of an outside corner. The diagonal
        // void beyond the tip can be outside the revealed part of the map.
        for (const [a,b] of [[side,prev],[prev,side]]) {
          points.push({ x: c.x + a.x*4.4 + b.x*3.8, z: c.z + a.z*4.4 + b.z*3.8,
            sides: [side, prev] });
        }
      }
      edges.push(side);
    }
  }
  return points;
}

function edgeNormal(a, b) {
  for (const n of a.sides) for (const next of b.sides) {
    const dx = b.x - a.x, dz = b.z - a.z;
    const out = dx * n.x + dz * n.z, along = Math.abs(dx * n.z - dz * n.x);
    if (n.x === next.x && n.z === next.z && Math.abs(out) <= (a.sides.length > 1 ? 1.2 : 0.95) && along >= 1) return n;
    // The inside of a bend has a single void quadrant. Start turning while
    // there is still a boundary, aiming into the adjoining perpendicular lip.
    const back = dx * next.x + dz * next.z;
    if (n.x * next.x + n.z * next.z === 0 && out >= 1 && out <= 3.8 && back <= -1 && back >= -4) return n;
  }
}

function step(grid, route, a, b, length) {
  const { cells, key, tileCenter } = grid;
  const normal = length <= 7.1 && edgeNormal(a, b);
  // At the outside of a bend the native stop can leave Wilson on the
  // previous face, just short of the corner. Directional walking presses
  // out against the new side before sliding along it. Check that contour.
  const straight = normal && b.sides.some(s => s.x === normal.x && s.z === normal.z);
  const push = straight ? Math.max(0, (b.x-a.x)*normal.x + (b.z-a.z)*normal.z) : 0;
  const sx = a.x + (push ? push*normal.x : 0), sz = a.z + (push ? push*normal.z : 0);
  let unknown = false, overhang = false;
  const steps = Math.ceil(length * 5);
  for (let i = 1; i <= steps; i++) {
    const x = sx + (b.x - sx) * i / steps, z = sz + (b.z - sz) * i / steps;
    const c = cells.get(key(x, z));
    if (!c) {
      // Price the rounded tip only for a future turn. Re-observe from
      // the near face before sending any leg that would cross the tip.
      if (straight && a.sides.length === 2 && a.first && supported(grid, x, z, route, 0.08)) continue;
      return;
    }
    if (c.transition) return;
    if (c.brick) {
      const [u,v] = tileCenter({ x, z }), k = [u,v].join(',');
      if (!route.includes(c) || c.hazards.has(k)) return;
      // A click onto the lip can curve toward its supporting brick.
      // Approach the bend from the dry tile center before sliding past
      // a web on the inside. A straight edge input has no native detour.
      if (!normal) for (const n of b.sides) {
        const h = u - n.x*4, w = v - n.z*4;
        if ((x-u)*n.x + (z-v)*n.z < -0.5 && cells.get(key(h,w))?.hazards.has([h,w].join(','))) return;
      }
      // WALKTO rounds a diagonal. Skimming a creep corner can release
      // droppers between two web-free observations. Stage on the dry side.
      if (!normal && Math.abs(x-u) > 1.4 && Math.abs(z-v) > 1.4) {
        const h = u + Math.sign(x-u)*4, w = v + Math.sign(z-v)*4;
        const web = (a,b) => cells.get(key(a,b))?.hazards.has([a,b].join(','));
        if (web(h,v) || web(u,w) || web(h,w)) return;
      }
      if (c.tiles.get(k)?.web !== false) unknown = true;
    } else {
      if (!supported(grid, x, z, route, 0.08)) return;
      // WALKTO may route inward from the overhang even with a clear
      // line and a dry destination. Only steer along a webbed bank.
      if (!normal && (b.sides.length || i * length / steps > 1.25)) {
        const [u, v] = tileCenter({x,z});
        for (const [,dx,dz] of directions) {
          const h = u + dx / 2, k = v + dz / 2;
          if (cells.get(key(h,k))?.hazards.has([h,k].join(','))) return;
        }
      }
      overhang = true;
    }
  }
  const {x, z} = b;
  if (normal) {
    return { cost: length + 3, verb: 'follow_cave_edge',
      args: { x, z, void_x: a.x + 2.25 * normal.x, void_z: a.z + 2.25 * normal.z } };
  }
  // Do not click across a bend in the lip. Native pathfinding could cut
  // inward over the web even when both endpoints are clear.
  if (a.sides.length && b.sides.length && overhang && !route.some(c => inLane(a, c) && inLane(b, c))) return;
  return { cost: length + 3 + (unknown ? 5 : 0), verb: 'move_to', args: { x, z, avoid_webs: true } };
}

export function labyrinthStep(observation, goal, memory = {}) {
  const blocked = reason => ({ status: 'blocked', reason });
  const p = observation.player;
  const search = goal?.type === 'labyrinth' && goal.x === undefined && goal.z === undefined;
  if (!point(p) || !(search || point(goal)) || observation.world?.shard !== 'caves')
    return blocked('Choose a revealed Labyrinth lane while in the caves.');
  if (p.movement_prediction === true) return blocked('Cave edge walking requires Lag Compensation off.');
  if (p.moving) return { status: 'waiting', reason: 'Check the stopped position before the next edge step.' };
  if (!p.in_light || observation.terrain?.web !== false || !observation.terrain.passable)
    return blocked('Check the current light and web-free footing before advancing.');
  if (!/^(BRICK(_GLOW)?|IMPASSABLE)$/.test(observation.terrain.terrain_type)) {
    // Allow smooth handoff from find_poi("labyrinth") when Wilson stands on dry threshold
    // mud/ruins immediately beside a confirmed Labyrinth entrance brick.
    if (search && list(observation.map_samples).length) {
      const entryGrid = revealedMaze(observation, memory.navigation);
      if (entryGrid.maze.length) {
        const failed = list(memory.failed_moves);
        let bestEntry = null;
        let bestDist = Infinity;
        for (const c of entryGrid.cells.values()) {
          if (!c.brick && !c.transition) continue;
          for (const [k4, t] of c.tiles.entries()) {
            if (t.kind !== 'brick' || t.web !== false || c.hazards.has(k4)) continue;
            const landing = { x: t.tile[0], z: t.tile[1] };
            const d = distance(p, landing);
            if (d < 1.1 || d > 12 || d >= bestDist) continue;
            if (failed.some(m => distance(m, landing) < 0.5)) continue;
            bestDist = d;
            bestEntry = landing;
          }
        }
        if (bestEntry) {
          return {
            status: 'running',
            command: { verb: 'move_to', args: { ...bestEntry, avoid_webs: true } },
            reason: 'Step onto the confirmed Labyrinth entrance brick.',
          };
        }
      }
    }
    return blocked('Check the current light and web-free footing before advancing.');
  }
  if (!list(observation.map_samples).length)
    return { status: 'waiting', reason: 'Wait for the first local terrain survey before choosing a brick lane.' };
  const grid = revealedMaze(observation, memory.navigation);
  if (list(memory.lane_landings).filter(q => distance(p, q) <= 0.85).length >= 3)
    return blocked('Returned to the same footing three times. Inspect the lane before retrying.');
  const exit = search && exitCue(grid);
  if (exit) {
    const next = connectorStep(grid, null, list(memory.failed_moves), exit);
    if (next) return next;
  }
  const atBank = search && (!grid.here || narrowBridge(grid,grid.here,true));
  if (atBank) {
    const next = connectorBank(grid, list(memory.failed_moves));
    if (next) return next;
  }
  if (search && grid.here) {
    const fronts = mazeFrontiers(grid, observation, memory.map_prediction);
    if (!fronts.length && !grid.here.links.length && grid.here.transitions.length) {
      const next = connectorBank(grid, list(memory.failed_moves)) ?? connectorStep(grid, null, list(memory.failed_moves));
      if (next) return next;
    }
    if (!fronts.length)
      return blocked('No unexplored connected brick branch remains in view. Inspect the entrance, room edges and earlier forks.');
    // Several survey gaps can require the same blocked turn. Count
    // distinct local approaches against the three attempts per landing.
    const tried = new Set();
    for (const target of fronts) {
      const path = approach(grid, target);
      const end = path.at(-1);
      if (!end || tried.has(end)) continue;
      tried.add(end);
      const next = laneStep(grid, observation, memory, target, true, path);
      if (next?.command) return next;
      // A far bend can be missing its outer bank from this survey.
      // Get a closer look along this branch before trying a different one.
      for (const cell of path.slice(1,-1).reverse()) {
        if (cell.walked || inLane(grid.foot, cell)) continue;
        const nearer = laneStep(grid, observation, memory, cell, true);
        if (nearer?.command) return nearer;
      }
      if (tried.size === 3) break;
    }
  } else {
    const next = laneStep(grid, observation, memory, search ? undefined : goal, search);
    if (next) return next;
  }
  if (search && !atBank) {
    const next = connectorBank(grid, list(memory.failed_moves));
    if (next) return next;
  }
  return blocked('No clear checked step to this lane. Inspect the nearest web, lip and turn.');
}

function laneStep(grid, observation, memory, target, search, path = target ? approach(grid, target) : []) {
  const p = observation.player;
  const route = [...path], end = route.at(-1);
  if (!search && end && inLane(p, end)) return { status: 'succeeded', reason: 'Reached the requested Labyrinth lane on clear footing.' };
  if (!end) return connectorStep(grid, target, list(memory.failed_moves));
  // A web can force a turn around a side opening, then back onto the
  // desired branch. Include its adjoining banks without changing the goal.
  for (let i = 0; i < 2; i++) {
    for (const c of [...route]) for (const n of c.links) if (!route.includes(n)) route.push(n);
  }
  // A click inside a chair or vase can meet the one-unit arrival test
  // while Wilson still pushes against it. Leave those points out so
  // the next survey actually sees him stopped.
  const points = footing(grid, route).filter((p,i) => !i || !list(observation.obstacles)
    .some(o => point(o) && distance(o,p) < o.clearance));
  const [start] = points;
  start.cost = 0;
  const limit = observation.inventory?.equipped?.hands?.prefab === 'torch' ? 6 : 11.8;
  // Plan a few cells ahead, then issue just one checked leg. The actual
  // landing can differ even on success, especially on an overhang.
  while (true) {
    let a;
    for (const pt of points) if (!pt.done && pt.cost < (a?.cost ?? Infinity)) a = pt;
    if (!a) break;
    a.done = true;
    if (a.first && inLane(a, end)) {
      const { verb, args } = a.first;
      if (search) return { status: 'running', command: { verb, args },
        reason: `Scout the connected brick branch toward (${target.x}, ${target.z}) for the Guardian.` };
      return { status: 'running', command: { verb, args }, reason: verb === 'follow_cave_edge'
        ? 'Slide along the lit boundary before checking the next brick lane.'
        : 'Cross a revealed brick lane with the native web guard.' };
    }
    for (const b of points) {
      if (b.done) continue;
      const length = distance(a, b);
      if (length < 1.1 || length > limit || a.cost + length + 3 >= (b.cost ?? Infinity)) continue;
      if (a === start && list(memory.failed_moves).some(m => distance(m,b) < 0.5)) continue;
      const leg = step(grid, route, a, b, length);
      if (!leg || a.cost + leg.cost >= (b.cost ?? Infinity)) continue;
      b.cost = a.cost + leg.cost;
      b.first = a.first ?? leg;
    }
  }
}
