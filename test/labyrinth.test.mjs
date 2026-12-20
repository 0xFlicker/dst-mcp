import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import { GameBridge } from '../src/bridge.mjs';
import { createMcp } from '../src/tools.mjs';
import { createNavigation, observeNavigation } from '../src/navigation.mjs';
import { createSurvivalMemory, planSurvival, recordSurvivalResult } from '../src/survival.mjs';
import { labyrinthStep, mazeFrontiers, revealedMaze } from '../src/labyrinth.mjs';

const brick = (x, z, web = false) => ({ x, z, terrain_type: 'BRICK', passable: true, web });
const gap = (x, z) => ({ x, z, terrain_type: 'IMPASSABLE', passable: false, web: false });
const lip = (x, z) => ({ ...gap(x,z), passable: true, overhang: true });
const goal = { type: 'labyrinth', x: 20, z: 4 };
function crossing(at = brick(4,4)) {
  const lantern = { prefab: 'lantern', item_id: 'lamp', count: 1, location: 'equipped', percent: 0.9 };
  const map_samples = [];
  for (let x = 2; x < 32; x += 4) {
    for (const z of [2,6]) map_samples.push(brick(x,z,x >= 8 && x < 16));
    map_samples.push(gap(x,-2), gap(x,10));
  }
  return { lifecycle: 'in_game', world: { id: 'cave', shard: 'caves', day: 7, phase: 'night' },
    player: { x: at.x, z: at.z, health: { current: 150 }, hunger: { current: 145 },
      sanity: { current: 130, percent: 0.65 }, controls_enabled: true, in_light: true, movement_prediction: false },
    inventory: { items: [lantern], counts: { lantern: 1 }, equipped: { hands: lantern } },
    terrain: at, structures: [], threats: [], targets: [], mobs: [], local_control: { passage: {} }, map_samples };
}

test('a four-unit tile preserves its own side of a negative-coordinate seam', () => {
  const a = brick(-8.01, -6), b = lip(-7.92, -6);
  const nav = observeNavigation(createNavigation(), { ...crossing(a), map_samples: [b] });
  assert.deepEqual(nav.coverage.map(t => t.terrain_type).sort(), ['BRICK', 'IMPASSABLE']);
});

test('a one-tile entrance connects the cave lip to the regular maze using individually witnessed bricks', () => {
  const o = crossing(lip(-101.4, -579.6));
  o.terrain.tile_center = { x: -100, z: -580 };
  o.map_samples = [];
  for (const z of [-580,-584,-588,-592]) o.map_samples.push(brick(-104,z), gap(-100,z));
  for (const x of [-108,-112,-116,-120,-124,-128]) {
    o.map_samples.push(gap(x,-584), brick(x,-588), brick(x,-592), gap(x,-596));
  }
  // Both sides of the parallel passage pin the eight-unit alignment.
  for (const z of [-580,-584,-588,-592]) o.map_samples.push(brick(-96,z), brick(-92,z), gap(-88,z));
  const dest = { x: -126, z: -590 };
  const check = (x, z) => {
    const step = labyrinthStep(o,dest);
    assert.deepEqual(step.command, { verb: 'move_to', args: {x, z, avoid_webs:true} });
    Object.assign(o.player, { x, z });
    o.terrain = { ...brick(x, z), tile_center: { x, z } };
  };
  check(-104,-580);
  check(-104,-584);
  assert.equal(labyrinthStep(o,{x:-104,z:-584}).status,'succeeded');
  assert.equal(labyrinthStep(o,{x:-100,z:-584}).status,'blocked');
  check(-104,-588);
  check(-108,-588);
  assert.ok(revealedMaze(o).here.brick);
  assert.equal(labyrinthStep(o,dest).status,'running');
});

test('a gap, unseen tile, or spider web stops the four-unit entrance walk', () => {
  for (const cross of [[], [gap(2,6)], [brick(2,6,true)]]) {
    const o = crossing(brick(2,2));
    o.map_samples = [...cross, brick(2,10)];
    for (const z of [2,6,10]) o.map_samples.push(gap(-2,z), gap(6,z));
    assert.equal(revealedMaze(o).here, undefined);
    assert.equal(labyrinthStep(o,{x:2,z:10}).status,'blocked');
  }
});

const search = { type: 'labyrinth' };
const mazeFrontier = (grid,o) => mazeFrontiers(grid,o)[0];

// Four-unit survey tiles from the final bend. W is a walked brick,
// * a web, X a walked web, b a brick without current creep data and ? unseen terrain.
function exitSurvey(rows, at, rotate = false, [left,top] = [-76,-628], overhang = false) {
  const transform = (x, z) => {
    for (let i = 0; i < Number(rotate); i++) [x,z] = [-z+12,x-20];
    return { x, z };
  };
  const p = transform(...at);
  const o = crossing((overhang ? lip : brick)(p.x,p.z)), nodes = [];
  o.map_samples = [];
  o.terrain.tile_center = { x: Math.round(p.x/4)*4, z: Math.round(p.z/4)*4 };
  rows.split('/').forEach((row, j) => [...row].forEach((ch, i) => {
    if (ch === '?') return;
    const { x, z } = transform(left + 4*i, top - 4*j);
    const t = ch === '.' ? gap(x,z) : brick(x,z,ch === '*' || ch === 'X');
    if (ch === 'W' || ch === 'X') nodes.push(t);
    if (ch === 'm') t.terrain_type = 'MUD';
    if (ch === 'b') delete t.web;
    o.map_samples.push(t);
  }));
  return { o, m: { navigation: { nodes } }, transform };
}

test('the search waits for a local survey and follows the entrance inland at the first fork', () => {
  const rows = '????bmmmmmmbmmm.?/????....?..Bmmm.?/???..Bb.??.W..???/?bb?.B*....W..?.?/??b..***BBWW.bb.?/.bb..B*WWWBB.bb.?/????bBW...bb.bb.?/??bBBBB...*..bb.?/b.??.BBBB*****bb?/????.BbBBb*b*bb??/??b??......bb.???/?????.????.b?????/?????b?.?b???????';
  for (const rotate of [true,false]) {
    const {o,m,transform} = exitSurvey(rows, [-123.65,-595.72], rotate, [-148,-572]);
    assert.equal(labyrinthStep({...o,map_samples:[]},search,m).status,'waiting');
    assert.deepEqual(mazeFrontier(revealedMaze(o,m.navigation),o),transform(-102,-614));
    const cmd = labyrinthStep(o, search, m).command;
    assert.ok(cmd.args.avoid_webs);
    assert.ok(rotate ? cmd.args.x > o.player.x : cmd.args.z < o.player.z);
    // Without the muddy mouth, do not infer a compass direction.
    o.map_samples = o.map_samples.filter(t => t.terrain_type !== 'MUD');
    assert.notDeepEqual(mazeFrontier(revealedMaze(o,m.navigation),o),transform(-102,-614));
  }
});

test('search advances across isolated dry entrance tiles while the linked lanes are hidden', () => {
  const rows = '???..b?/???BB??/??.BB../...B**./.mmBm../mmmWm.?/mmWBm.?';
  for (const rotate of [false,true]) {
    const {o,m,transform} = exitSurvey(rows,[0,-1],rotate,[-12,16]);
    const move = labyrinthStep(o,search,m).command;
    assert.deepEqual(move,{verb:'move_to',args:{...transform(0,4),avoid_webs:true}});
    m.failed_moves = [transform(0,4)];
    assert.equal(labyrinthStep(o,search,m).status, 'blocked');
    delete m.failed_moves;
    const p = transform(0,4);
    for (const bad of [gap(p.x,p.z), brick(p.x,p.z,true), {...brick(p.x,p.z),web:undefined}]) {
      const map_samples = o.map_samples.map(t => t.x === p.x && t.z === p.z ? bad : t);
      assert.equal(labyrinthStep({...o,map_samples},search,m).status, 'blocked');
    }
  }
});

const webNeck = '???.BB*BB?b?/???.B***BB??/????..*...bb/????..B...b?/????.**B***?/??...***B*bb/??.BWW....b?/??.WB..?????/...W**.?????/mmmWm..????';
test('take the dry lip of an entrance web before turning back down a walked causeway', () => {
  const rows = '..bb.....????????/..bb.Bb..????????/..bbBb*B...??????/..******Wm..?????/?.......WWm..????/????.....WWm..???/bbbbWWWWWWWWm..../????.....mmBWmmmm/????????.mmmbWmmm/????????.mmmmbbmm';
  for (const rotate of [false,true]) {
    const {o,m,transform} = exitSurvey(rows,[-304.89,656.65],rotate,[-336,672]);
    assert.deepEqual(labyrinthStep(o,search,m).command,
      {verb:'move_to',args:{...transform(-307.25,657),avoid_webs:true}});
  }
});

const exitFork = '????............./?.??.BbBBWW***Wbb/?.??.bBBWB****Wbb/?.??...WB..**..WW/?..?...WW..BB..Wb/?bb..BbWW..BB..WW/?b***bBWW..bb..WW/?.b..BBWW......WW/?.b....WW......Wb/?.b?.bbWW..bbWWWb';
const exitBank = '??b.??.BBBWb/mmb.??...Wb./?mB..?...WW./mmBBB..WBWW./???B***BBWW./?mB.B..BBWW./mm?.b....WW./??b.b..bBWW.';
test('approach a narrow webbed crossing with a visible far bank before retracing the maze', () => {
  for (const rotate of [false,true]) {
    const {o,m,transform} = exitSurvey(exitFork,[-395.93,733.08],rotate,[-428,748]);
    const target = transform(-406,726);
    assert.deepEqual(mazeFrontier(revealedMaze(o,m.navigation),o),target);
    const dark = exitSurvey(exitFork.replaceAll('*','b'),[-395.93,733.08],rotate,[-428,748]);
    assert.deepEqual(mazeFrontier(revealedMaze(dark.o,dark.m.navigation),dark.o),target);
    for (const p of [[-412,728],[-416,724],[-416,720],[-420,728]]) {
      const {x,z} = transform(...p);
      const broken = {...o,map_samples:o.map_samples.filter(t => t.x!==x || t.z!==z)};
      assert.notDeepEqual(mazeFrontier(revealedMaze(broken,m.navigation),broken),target);
    }
  }
});

test('survey a one-tile passage before backtracking past a web, even before its bend or mud is visible', () => {
  const fork = '??????.????b??????????/?????b?.???.??????????/?????bB.?.B.??????????/????.bB.?BB.?bb???????/????.BB?.BB..bb???????/??b..BB..BB.?Bb.??????/???..bB..WB.?bb.??????/????.B***WB..bbb??????/????.bB*bWB..*bbb?????/???bbbb..WB****....?.?/???bbbb..W****b......./???......Wb......bbbbb/???..???.bW......bbbbb/??bbb.??.WWWbbb......*';
  for (const rotated of [0,1,2,3]) {
    const {o,m,transform} = exitSurvey(fork,[-641.6,518.7],rotated,[-676,540]);
    const target = transform(-638,526);
    assert.deepEqual(mazeFrontier(revealedMaze(o,m.navigation),o),target);
    for (const [x,z] of [[-640,532],[-632,532],[-636,532]]) {
      const p = transform(x,z);
      const partial = {...o,map_samples:o.map_samples.filter(t => t.x !== p.x || t.z !== p.z)};
      assert.notDeepEqual(mazeFrontier(revealedMaze(partial,m.navigation),partial),target);
    }
    const mouth = transform(-636,532);
    o.structures.push({prefab:'dropperweb',...mouth});
    assert.notDeepEqual(mazeFrontier(revealedMaze(o,m.navigation),o),target);
    o.structures.length = 0;
    Object.assign(o.player,transform(-636,528));
    o.terrain = {...brick(o.player.x,o.player.z), tile_center:transform(-636,528)};
    const enter = labyrinthStep(o,search,m);
    assert.deepEqual(enter.command,{verb:'move_to',args:{...mouth,avoid_webs:true}});
    m.navigation.nodes.push(o.terrain);
    Object.assign(o.player,mouth);
    o.terrain = {...brick(mouth.x,mouth.z),tile_center:mouth};
    const beyond = transform(-636,536);
    o.map_samples.push(brick(beyond.x,beyond.z));
    assert.deepEqual(labyrinthStep(o,search,m).command,{verb:'move_to',args:{...beyond,avoid_webs:true}});
    m.failed_moves = [beyond];
    assert.notDeepEqual(labyrinthStep(o,search,m).command?.args,{...beyond,avoid_webs:true});
  }
});

test('a narrow shortcut between linked lanes does not advertise a hidden room', () => {
  const rows = '...b*..bb..**bbbb/b..bb..bb..*b..../b..bb..BB..bb...?/bbbbb*BBB..Bbbb../bbbbbBBBB..BBbb../.......BW..bb..../.??....BW..BB..?./.bbbbBBBBBBBBbbbb/.bbbbBB*BBBBbbbbb/...b...**......../??.b...?B.?...???/?.bbbbb?bb?bbbbbb/.?b?bbb?bb?bbb?bb/bb??..??b.?...?bb/b????????????????/?????????????????';
  for (const rotate of [false,true]) {
    const {o,m,transform} = exitSurvey(rows,[452.39,312.56],rotate,[420,336]);
    const fronts = mazeFrontiers(revealedMaze(o,m.navigation),o);
    assert.ok(fronts.length);
    for (const z of [290,306]) assert.notDeepEqual(fronts[0],transform(434,z));
  }
});

test('rejoin the dry corner, walk the observed web edge and turn onto the mud approach', () => {
  for (const rotate of [false,true]) {
    for (const [at,aim,overhang] of [
      [[-404.01,730.4],[-408,728],true], [[-408,728],[-409,727.25],false],
      [[-408.33,728.04],[-411.25,727],false],
      [[-409,727.25],[-411.25,727],false], [[-410.7,727],null,true], [[-411.25,727],null,true]
    ]) {
      const {o,m,transform} = exitSurvey(exitBank,at,rotate,[-436,740],overhang);
      const cmd = labyrinthStep(o,search,m).command;
      if (aim) assert.deepEqual(cmd,{verb:'move_to',args:{...transform(...aim),avoid_webs:true}});
      else {
        assert.equal(cmd?.verb,'follow_cave_edge');
        const end = transform(-417.4,727);
        assert.ok(Math.hypot(cmd.args.x-end.x,cmd.args.z-end.z)<1.5);
      }
      m.failed_moves = [cmd.args];
      assert.notDeepEqual(labyrinthStep(o,search,m).command,cmd);
    }
    const rows = '??mB.??.bBbW/mmmb.??...Wb/??mB......WW/mmmBBB..WBWW/???BB***BbWW/mmmb.B..BBWW/mmmB.B....WW/?mmb.b..bbWW';
    const {o,m,transform} = exitSurvey(rows,[-417.2,727.45],rotate,[-440,740],true);
    const {x,z} = transform(-412,727);
    m.navigation.nodes.push(lip(x,z));
    assert.deepEqual(labyrinthStep(o,search,m).command,
      {verb:'move_to',args:{...transform(-420,728),avoid_webs:true}});
  }
});

test('a web across the neck uses the exposed bank, including the outer tip and inner bend', () => {
  for (const rotate of [true,false]) {
    for (const [at,aim,normal] of [
      [[7.92,-0.03],[4.75,1]], [[4.69,1.04],[5,3.25]],
      [[4.99,3.19],[5.6,9.8],[-1,0]], [[5.50,9.63],[9.6,12],[0,1]],
      [[9.59,14.48],[4,17.6],[-1,0]]
    ]) {
      const {o,m,transform} = exitSurvey(webNeck,at,rotate,[-12,24],!!normal);
      const cmd = labyrinthStep(o,search,m).command;
      assert.equal(cmd?.verb,normal ? 'follow_cave_edge' : 'move_to',String(at));
      const p = transform(...aim);
      assert.ok(Math.hypot(cmd.args.x-p.x,cmd.args.z-p.z) < 0.01,String(at));
      if (normal) {
        const v = transform(at[0]+2.25*normal[0],at[1]+2.25*normal[1]);
        assert.ok(Math.hypot(cmd.args.void_x-v.x,cmd.args.void_z-v.z) < 0.01);
      } else assert.equal(cmd.args.avoid_webs,true);
      m.failed_moves = [p];
      assert.notDeepEqual(labyrinthStep(o,search,m).command,cmd);
    }
  }
});

test('a missing bank, an unseen void or a web on the staging tile prevents lining up', () => {
  for (const [x,z,obstacle] of [[8,8,null],[4,8,null],[4,4,brick(4,4)],[4,0,brick(4,0,true)]]) {
    const {o,m} = exitSurvey(webNeck,[7.92,-0.03],false,[-12,24]);
    o.map_samples = o.map_samples.filter(t => t.x!==x || t.z!==z);
    if (obstacle) o.map_samples.push(obstacle);
    assert.doesNotMatch(labyrinthStep(o,search,m).reason,/Line up/);
  }
});

test('a neighboring den does not close the last dry tile of an irregular approach', () => {
  const rows = '?????b?/???.?*?/???BBb./??.BB../...B**./.mmBm.?/mmmWm.?/mmWWm.?';
  for (const rotate of [false,true]) {
    const {o,m,transform} = exitSurvey(rows,[0,-0.03],rotate,[-12,20]);
    o.structures.push({prefab:'dropperweb',...transform(7.36,3.08)});
    assert.deepEqual(labyrinthStep(o,search,m).command,
      {verb:'move_to',args:{...transform(0,4),avoid_webs:true}});
  }
});

test('turn from the actual short landing at an exposed tip without reversing along the same edge', () => {
  const rows = '???b??b??????/..bb.?b?.????/..b****Bbb???/..b******b???/?.Bb......???/?.bB...?..???/..BW**..BB.??/..WW**..BB.??/..WW....Bb..?/..bB....Bb.??/WbbbBb..**..?/bbbbbb..**.??/........bb???';
  for (const rotate of [false,true]) {
    const {o,m,transform} = exitSurvey(rows,[6.499,1.426],rotate,[-16,24],true);
    const cmd = labyrinthStep(o,transform(2,14),m).command;
    assert.equal(cmd.verb,'follow_cave_edge');
    const end = transform(0,2.4), outside = transform(6.499,3.676);
    assert.ok(Math.hypot(cmd.args.x-end.x,cmd.args.z-end.z)<0.01);
    assert.ok(Math.hypot(cmd.args.void_x-outside.x,cmd.args.void_z-outside.z)<0.01);
  }
});

test('a single clipped corner with an unwalked brick path to mud outweighs a distant branch', () => {
  const rows = '..**.????????/..**...??????/..b*Bb.??????/..bBbB..bB???/..Bb..BBBbm??/..bWBBB..B???/..BWWWBB.Bmm?/..bWWBBB.B???/..BW.......m?/..bW...??????/..Wb**.????.?/..bbb*.....??/..*b....bb.??';
  for (const rotate of [true,false]) {
    const {o,m,transform} = exitSurvey(rows,[-0.06,0],rotate,[-24,24]);
    const leg = transform(4,8);
    const broken = o.map_samples.filter(t => t.x !== leg.x || t.z !== leg.z);
    for (const map_samples of [broken, [...broken,brick(leg.x,leg.z,true)],o.map_samples.filter(t=>t.terrain_type!=='MUD')]) {
      assert.doesNotMatch(labyrinthStep({...o,map_samples},search,m).reason,/mud border/);
    }
    for (const step of [[0,4],[0,8],[4,8],[8,8],[12,8]]) {
      const plan = labyrinthStep(o,search,m), p = transform(...step);
      assert.match(plan.reason,/mud border/);
      assert.deepEqual(plan.command,{verb:'move_to',args:{...p,avoid_webs:true}});
      m.navigation.nodes.push(o.terrain);
      Object.assign(o.player,p);
      o.terrain = {...brick(p.x,p.z),tile_center:p};
    }
  }
});

test('the maze avoids clicking inside stationary rubble even when the arrival disk overlaps dry ground', () => {
  const o = crossing();
  for (const t of o.map_samples) t.web = false;
  const first = labyrinthStep(o,goal).command.args;
  for (const [dx,dz] of [[-0.29,0.42],[0.19,-0.33]]) {
    const x = first.x+dx, z = first.z+dz;
    o.obstacles = [{x,z,clearance:0.75}];
    const cmd = labyrinthStep(o,goal).command;
    assert.ok(Math.hypot(cmd.args.x-x,cmd.args.z-z) >= 0.75);
    assert.ok(cmd.args.avoid_webs || cmd.verb === 'follow_cave_edge');
  }
});

test('a supported inside turn can keep sliding from the actual native landing', () => {
  const rows = '?.WbBB....../..BWBB.?...?/BB*W....*b../B***....Bb.?/..***BB**b??/?.***B***b??/?...BB..bb??/???.BB..b???';
  const {o,m} = exitSurvey(rows,[-144.479,-625.234],false,[-160,-612],true);
  const cmd = labyrinthStep(o,search,m).command;
  assert.equal(cmd.verb,'follow_cave_edge');
  assert.ok(cmd.args.x > -144 && cmd.args.z === -625.6 && cmd.args.void_z > o.player.z);
});

test('stage clear of a web corner even when the nominal diagonal misses by a fraction', () => {
  const rows = '**b.??????/*bB.....??/.BBBBBb???/.WWBBBBBb?/...*B.????/??.**....?/??.*B..b??/...BB..b??/.**b?b????/.*bbbb????';
  for (const rotate of [true,false]) {
    const {o,m,transform} = exitSurvey(rows,[-72.111,-616.005],rotate,[-84,-604]);
    const goal = transform(-70,-630);
    const first = labyrinthStep(o,goal,m).command;
    assert.deepEqual(first, {verb:'move_to',args:{...transform(-68,-616),avoid_webs:true}});
    Object.assign(o.player,transform(-68,-616));
    o.terrain = {...brick(o.player.x,o.player.z),tile_center:transform(-68,-616)};
    const next = labyrinthStep(o,goal,m).command;
    assert.ok(next.args.avoid_webs && [-620,-622].some(z => {
      const p = transform(-65.6,z);
      return next.args.x === p.x && next.args.z === p.z;
    }));
  }
});

test('walk straight to the dry brick before a long diagonal to the lip can curve into a den', () => {
  const rows = '??????b??/????.?b??/????.?B??/???..Bb../??.BB**.?/??.BB**.?/??...**../?....b*../?BB..WB.?/?bb..WB..';
  for (const rotate of [false,true]) {
    const {o,m,transform} = exitSurvey(rows,[7.99,4.04],rotate,[-8,24]);
    const cmd = labyrinthStep(o,search,m).command;
    assert.deepEqual(cmd, {verb:'move_to',args:{...transform(8,8),avoid_webs:true}});
    const at = transform(8,8);
    Object.assign(o.player, at);
    o.terrain = {...brick(at.x,at.z), tile_center:at};
    const next = labyrinthStep(o,search,m).command;
    const edge = transform(9.6,14);
    assert.ok(next.args.avoid_webs && Math.hypot(next.args.x-edge.x,next.args.z-edge.z) < 0.01);
  }
});

test('approach the dry end of the visible bank before diverting into a boxed arm', () => {
  const rows = '??BB*B??/??B***??/....**../....**../..BBBB../..BBBB../....BB../....BB../........';
  for (const rotate of [false,true]) {
    const {o,m,transform} = exitSurvey(rows,[15.98,3.96],rotate,[-4,24]);
    const cmd = labyrinthStep(o,search,m).command;
    const edge = transform(18.4,8);
    assert.equal(cmd.verb,'move_to');
    assert.ok(cmd.args.avoid_webs && Math.hypot(cmd.args.x-edge.x,cmd.args.z-edge.z) < 0.01);
  }
});

test('a fully webbed route allows another checked frontier only in search mode', () => {
  const rows = '..??????????/..bb.???????/..bb..b?????/..b*..**.???/..*B..**????/b*****BB.???/Wb***BB?????/......BB.???/...??.B*.???/bb.??.***bb?/bb....**b???/WWbb..bb.???/Wbbb..bb????/**....bb????';
  const {o,m} = exitSurvey(rows,[-78.46,-714.497],false,[-96,-688],true);
  const target = mazeFrontier(revealedMaze(o,m.navigation),o);
  assert.equal(labyrinthStep(o,target,m).status,'blocked');
  const next = labyrinthStep(o,search,m);
  assert.equal(next.status,'running');
  assert.ok(next.command.args.avoid_webs || next.command.verb === 'follow_cave_edge');
});

const exitBend = '.*b..Bbbb/.bW..*Bbb/*WBB***../BBWBB*B../.BBWB..??/..BBB.???/b..BB.???/B...Bb.??/b.?..B???/b.??.b???/b.??.b???/b.?..b???/..?.?b???';
const exitNeck = '.*b..bbbb/.bW..*bbb/*WBb***../bBWBB*b../.bBWB..??/..BWB.???/B..BW.???/b...BB.??/B.?..BBbB/b.??.B?m?/b.??.bm??/b.??.bm??/..?.mb???';
const exitRim = '.*b..bbbb/.bW..*bbb/*Wbb***../bbWbb*b../.bbWb..??/..BWB.???/b..BW..??/b...WB..?/b.?..WBBB/b.??.Bmmm/b.??.Bmm?/b.??.Bm?m/..?.mBmm?';

test('the clipped bend leads out on individual bricks even before mud is visible', () => {
  for (const rotate of [false,true]) {
    for (const [rows, start, destination] of [
      [exitBend, [-64,-644], [-60,-644]], [exitNeck, [-60,-652], [-60,-656]], [exitRim, [-56,-660], [-56,-664]],
    ]) {
      const {o,m,transform} = exitSurvey(rows,start,rotate);
      const plan = labyrinthStep(o,search,m);
      assert.equal(plan.status, 'running');
      assert.match(plan.reason, /mud border/);
      // Either first step around the open 2x2 bend reaches the same neck.
      const next = rows===exitBend && rotate ? transform(-64,-648) : transform(...destination);
      assert.deepEqual(plan.command, {verb:'move_to',args:{...next,avoid_webs:true}});
      assert.equal(o.map_samples.find(t => t.x===next.x && t.z===next.z).terrain_type,'BRICK');
    }
  }
});

test('clipped corners attract the lane search and never authorize a gap, den or failed step', () => {
  const {o,m} = exitSurvey(exitBend,[-72,-636]);
  m.navigation.nodes = m.navigation.nodes.filter(n => n.z>=-636);
  assert.deepEqual(mazeFrontier(revealedMaze(o,m.navigation),o),{x:-62,z:-646});
  for (const block of ['web','gap','den','unknown','failed']) {
    const {o,m} = exitSurvey(exitNeck,[-60,-652]);
    const bad = o.map_samples.find(t => t.x===-60 && t.z===-656);
    if (block==='web') bad.web=true;
    if (block==='gap') Object.assign(bad,gap(bad.x,bad.z));
    if (block==='den') o.structures.push({prefab:'dropperweb', x:-57,z:-657});
    if (block==='unknown') o.map_samples=o.map_samples.filter(t=>t!==bad);
    if (block==='failed') m.failed_moves=[bad];
    const step = labyrinthStep(o,search,m).command?.args;
    assert.ok(!step || step.x!==bad.x || step.z!==bad.z, block);
  }
});

test('a broad survey gap does not outweigh a dry fork two links closer', () => {
  const o = crossing();
  o.map_samples = [];
  for (let x = -14; x <= 38; x += 4) {
    o.map_samples.push(brick(x,2), brick(x,6));
    if (x < 32) o.map_samples.push(gap(x,-2), gap(x,10));
  }
  assert.deepEqual(mazeFrontiers(revealedMaze(o),o), [{x:-12,z:4},{x:36,z:4}]);
  const step = labyrinthStep(o,search).command;
  assert.ok(step.args.avoid_webs && step.args.x < o.player.x);
});

test('several distant gaps behind one blocked turn leave another checked bank available', () => {
  const rows = [
    '?????????????.bb.?..bb','????????????..bb...?bb','???????????b..bbbb.?..',
    '??????????bb..**bB.???','?????????.bb..**...???','?????????.bb..**.....?',
    '??????????..?.b*WWWb.?','????????......bbWbbB.?','???????bb******W.....?',
    '???????bbb*b*XXW.....?','???????b..**..WWB*bb.?','???????b..*B..W****b.?',
    'bbbbbbbb..**..X*.....?','bbbbbbbb..*B..BX.WW..?','..bb..bb..BB..BBWW*W..',
    '..bb..bb..bB..******Wm..??','?...................WWm..?',
    '.....................WWm..','WWWWWWbWWWWWWWWWWWWbWWWWm.',
    '.....................mmWbm',
  ].join('/');
  for (const rotate of [false,true]) {
    const { o, m, transform } = exitSurvey(rows, [-330.5,669.37], rotate, [-384,720], true);
    for (const [x,z] of [[-331.96,683.61],[-344.69,679.01],[-343.96,687.75],[-332.50,687.74],[-343.69,672.46]])
      o.structures.push({ prefab:'dropperweb', ...transform(x,z) });
    const fronts = mazeFrontiers(revealedMaze(o,m.navigation),o);
    assert.ok(fronts.length > 3);
    for (const front of fronts.slice(0,3)) assert.equal(labyrinthStep(o,front,m).status,'blocked');
    const step = labyrinthStep(o,search,m).command;
    assert.equal(step.verb,'follow_cave_edge');
    const next = transform(-330.4,676);
    assert.ok(Math.hypot(step.args.x-next.x,step.args.z-next.z) < 0.01);
  }
});

test('a newly visible den does not immediately reverse the search through a walked junction', () => {
  const o = crossing(brick(12,4));
  o.map_samples.push(brick(-6,2), brick(-6,6), gap(-6,-2), gap(-6,10));
  for (const t of o.map_samples) t.web = t.x > 16 && t.x < 24 && t.passable;
  const grid = revealedMaze(o, { nodes: [brick(4,4)] });
  assert.deepEqual(mazeFrontier(grid,o), { x:28, z:4 });
  o.map_samples.push(gap(34,2),gap(34,6));
  assert.deepEqual(mazeFrontier(revealedMaze(o,{nodes:[brick(4,4)]}),o), { x:-4, z:4 });
});

function doubleBend(at) {
  const o = crossing(at);
  o.map_samples = [];
  for (let x = -6; x < 40; x += 4) for (let z = -14; z < 24; z += 4) {
    const lane = x > 0 && x < 32 && z > 0 && z < 8;
    const spur = z < 0 && z > -8 && (x > 8 && x < 16 || x > 24 && x < 32);
    const web = lane && (x < 12 || x > 16 && x < 28);
    o.map_samples.push(lane || spur ? brick(x,z,web) : gap(x,z));
  }
  return o;
}

test('a convex turn stages before the unknown tip and uses the new normal after the actual stop', () => {
  const o = doubleBend(lip(-0.64,6.36));
  const end = { ...goal, x:12, z:-4 };
  o.map_samples = o.map_samples.filter(q => q.x >= 0 || q.z >= 0);
  const p = labyrinthStep(o,end).command;
  assert.equal(p.verb,'follow_cave_edge');
  assert.ok(p.args.x < 0 && p.args.z > 0 && p.args.z < 1 && p.args.void_x < -1);
  const turn = labyrinthStep(doubleBend(lip(-0.50003,0.21)),end).command;
  assert.equal(turn.verb,'follow_cave_edge');
  assert.ok(turn.args.x > 4 && turn.args.z < 0 && turn.args.void_z < -1);
  const land = labyrinthStep(doubleBend(lip(7.07,-1.35)),end).command;
  assert.equal(land.verb,'move_to');
  assert.ok(land.args.avoid_webs && land.args.x > 8 && land.args.z < 0);
});

test('a clear destination across a webbed lip still requires steering through the inside bend', () => {
  const o = doubleBend(lip(19.51,-0.5));
  const step = labyrinthStep(o,{...goal,x:28}).command;
  assert.equal(step.verb,'follow_cave_edge');
  assert.ok(step.args.x > 20 && step.args.x < 24 && step.args.void_z < -1);
});

test('Guardian search leaves a boxed web alone and follows a walked lane to an open branch', () => {
  const o = crossing(brick(12,4));
  for (const p of o.map_samples) p.web = p.x < 8 && p.passable;
  o.map_samples.push(gap(-2,2),gap(-2,6),brick(-10,2),brick(-10,6));
  o.mobs.push({ prefab:'minotaur', dead:false, x:-10, z:2, target_id:'remote', guardian_approach:false });
  const navigation = { nodes: [brick(20,4)] };
  const grid = revealedMaze(o,navigation);
  assert.deepEqual(mazeFrontier(grid,o), { x:28, z:4 });
  const plan = labyrinthStep(o,search,{ navigation });
  assert.equal(plan.command.verb, 'move_to');
  assert.ok(plan.command.args.avoid_webs && plan.command.args.x > o.player.x);
  o.map_samples.push(gap(34,2),gap(34,6));
  assert.equal(labyrinthStep(o,search,{navigation}).status,'blocked');
});

test('a witnessed bearing can change the next unexplored branch without awarding a sighting', () => {
  const o = crossing(brick(12,4));
  for (const p of o.map_samples) p.web = false;
  const grid = revealedMaze(o);
  assert.equal(mazeFrontier(grid,o).x,4);
  for (const hint of [
    { medallion_markers:[{x:64,z:4}] },
    { structures:[{prefab:'mound',x:34,z:4},{prefab:'gravestone',x:34,z:6}] }
  ]) {
    const move = labyrinthStep({...o, ...hint},search);
    assert.equal(move.status,'running');
    assert.ok(move.command.args.x > 12);
  }
  assert.equal(labyrinthStep(o,{...search, x:20}).status,'blocked');
});

test('tile centers and observed lane boundaries align independently on a shifted shard', () => {
  const o = crossing(lip(6,-0.5));
  o.map_samples.push(gap(-2,2), gap(-2,6));
  for (const q of [o.terrain, o.player, ...o.map_samples]) {
    q.x += 2;
    q.z -= 2;
  }
  o.terrain.tile_center = { x: 8, z: -4 };
  const { cells, here, tileCenter } = revealedMaze(o);
  assert.deepEqual(tileCenter(o.player), [8,-4]);
  assert.deepEqual([here.x,here.z], [6,2]);
  assert.equal(cells.get('14,2').hazards.size, 4);
  const step = labyrinthStep(o, { ...goal, x:22, z:2 });
  assert.equal(step.command.verb, 'follow_cave_edge');
  assert.equal(step.command.args.void_x, 8);
  assert.ok(step.command.args.z < -2 && step.command.args.x > 12);
  const nav = observeNavigation(createNavigation(), { ...o, map_samples: [brick(8,-1.9)] });
  assert.deepEqual(nav.coverage.map(t => t.terrain_type).sort(), ['BRICK', 'IMPASSABLE']);
});

test('a known off-center den screens brick by tile center, never the entire eight-unit cell', () => {
  const o = crossing();
  o.structures = [{ prefab: 'dropperweb', x: 6.1, z: 6 }];
  o.map_samples.push(brick(2,2,true), { ...brick(3,2), web: undefined }, brick(3,3));
  const {cells} = revealedMaze(o), c = cells.get('4,4');
  assert.equal(c.tiles.get('2,2').web, true, 'dark samples cannot erase a current web');
  assert.equal(c.hazards.has('6,2'), true);
  assert.equal(c.tiles.get('6,2').web, false, 'den inference does not fabricate a witnessed tile');
  o.structures = [];
  o.map_samples = o.map_samples.filter(q => q.web !== true);
  const later = revealedMaze(o, { coverage: [brick(6,2,true)] });
  assert.equal(later.cells.get('4,4').tiles.get('6,2').web, false);
  assert.equal(later.cells.get('4,4').hazards.has('6,2'), false);
});

test('a blocked center requires staging and directional passes with a new outward point at each landing', () => {
  const staged = planSurvival(crossing(), goal).command;
  assert.equal(staged.verb, 'move_to');
  assert.equal(staged.args.avoid_webs, true);
  assert.ok(staged.args.x < 8 && Math.abs(staged.args.z - 4) > 4);
  const edge = planSurvival(crossing(lip(6,-0.5)), goal).command;
  assert.equal(edge.verb, 'follow_cave_edge');
  assert.ok(edge.args.x > 10 && edge.args.x <= 13.1 && edge.args.z < 0);
  assert.equal(edge.args.void_x, 6);
  assert.ok(edge.args.void_z < -1);
  const next = planSurvival(crossing(lip(11.7,-0.5)), goal).command;
  assert.equal(next.verb, 'follow_cave_edge');
  assert.equal(next.args.void_x, 11.7);
  assert.ok(next.args.x > edge.args.x);
  assert.equal(planSurvival(crossing(lip(18,-0.5)), goal).status, 'succeeded');
});

test('no shortcut across an unobserved lane, unlit position or web, even with a nominally reached cell', () => {
  const o = crossing();
  o.map_samples = o.map_samples.filter(q => q.x < 8 || q.x >= 16);
  assert.equal(labyrinthStep(o, goal).status, 'blocked');
  for (const bad of [{ terrain: brick(20,4,true) }, { player: { in_light: false } },
    { player: { movement_prediction: true } }, { world: { shard: 'surface' } }]) {
    const view = crossing(brick(20,4));
    for (const [k, v] of Object.entries(bad)) Object.assign(view[k],v);
    assert.equal(labyrinthStep(view,goal).status, 'blocked');
  }
  const rolling = crossing(lip(18,-0.5));
  rolling.player.moving = true;
  assert.equal(labyrinthStep(rolling,goal).status, 'waiting');
});

test('the maze task walks to a distant goal one visible stretch at a time and stops in the requested lane', () => {
  const o = crossing();
  for (let x = 34; x < 72; x += 4)
    o.map_samples.push(brick(x,2), brick(x,6), gap(x,-2), gap(x,10));
  for (const p of o.map_samples) p.web = false;
  const end = { ...goal, x: 68 };
  let steps = 0;
  while (steps < 12) {
    const plan = labyrinthStep(o, end);
    if (plan.status === 'succeeded') break;
    assert.equal(plan.command.verb, 'move_to');
    const { x, z, avoid_webs } = plan.command.args;
    assert.ok(avoid_webs && x > o.player.x && Math.hypot(x-o.player.x,z-o.player.z) <= 11.8);
    Object.assign(o.player, { x,z });
    o.terrain = brick(x,z);
    steps++;
  }
  assert.ok(steps >= 6 && steps < 12);
  assert.ok(o.player.x >= 64 && o.player.x < 72);
});

test('a clear lane uses a checked walk, preserves food and tops up the lantern before the crossing', () => {
  const o = crossing();
  for (const p of o.map_samples) p.web = false;
  o.inventory.items.push({ item_id: 'bulb', prefab: 'lightbulb', count: 6 });
  o.inventory.equipped.hands.percent = 0.54;
  assert.equal(planSurvival(o, goal).command.verb, 'refuel_lantern');
  o.inventory.equipped.hands.percent = 0.73;
  o.targets.push({ target_id: 'b', action: 'PICK', product: 'lightbulb', x: 4, z: 6, approach: { reachable: true } });
  const step = planSurvival(o,goal);
  assert.equal(step.command.verb, 'move_to');
  assert.equal(step.command.args.avoid_webs, true);
  assert.ok(step.command.args.x > 12 && step.command.args.x < 16);
});

test('edge refusal uses the actual landing and bounds repeated returns to the same footing', () => {
  const o = crossing(lip(6,-0.5));
  let m = createSurvivalMemory(o,goal);
  const refusal = { ...planSurvival(o,goal,m).command, status: 'failed', error: 'boundary ended' };
  for (let i = 0; i < 3; i++) m = recordSurvivalResult(m,refusal,o);
  assert.match(labyrinthStep(o,goal,m).reason,/three times/);
  assert.equal(labyrinthStep(crossing(lip(10,-0.5)),goal,m).status,'running');
});

test('MCP previews and chains one edge at a time, then stops for a connected living Guardian', async () => {
  const bridge = new GameBridge(), server = createMcp(bridge);
  const client = new Client({ name: 'labyrinth-test', version: '1' });
  const [a,b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  try {
    const frame = (seq, observation, results = []) => bridge.exchange({ session: 'labyrinth', seq, observation, results, lifecycle: 'in_game' });
    const view = crossing(lip(6,-0.5));
    frame(1, view);
    const call = (name, args) => client.callTool({ name: 'dst_' + name, arguments: args });
    assert.equal((await call('task_start', { goal: { type: 'labyrinth', x: 4 } })).isError, true);
    const scout = await call('plan', { goal: search });
    assert.equal(scout.structuredContent.plan.command.verb, 'follow_cave_edge');
    const preview = (await call('plan', { goal })).structuredContent.plan;
    const job = (await call('task_start', { goal })).structuredContent;
    const edge = frame(2, view).command;
    assert.deepEqual([edge.verb, edge.args], ['follow_cave_edge', preview.command.args]);
    assert.equal(frame(3, view).command.id, edge.id);
    const after = crossing(lip(11.7,-0.5));
    const result = [{ id: edge.id, status: 'succeeded', result: { directional:true, x:11.7, z:-0.5, on_web:false } }];
    const next = frame(4,after,result).command;
    assert.equal(next.verb,'follow_cave_edge');
    assert.notEqual(next.id,edge.id);
    assert.equal(next.args.void_x,11.7);
    assert.equal(frame(5,after,result).command.id,next.id);
    const mob = { prefab: 'minotaur', target_id: 'boss', dead: false, guardian_approach: false };
    assert.equal(frame(6,{...after,mobs:[mob]}).command.id,next.id);
    mob.guardian_approach = true;
    assert.equal(frame(7,{...after,mobs:[mob]}).command,null);
    assert.equal((await call('plan', { goal })).structuredContent.plan.status, 'blocked');
    assert.equal(bridge.action(next.id).status,'cancelled');
    const stop = frame(8,{...after,mobs:[mob]}).command;
    assert.equal(stop.verb,'stop');
    assert.equal(stop.args.action_id,next.id);
    assert.match(bridge.tasks.status(job.id).reason,/paired save/);
    assert.notEqual(bridge.tasks.status(job.id).status, 'succeeded');
  } finally {
    await client.close();
    await server.close();
  }
});
