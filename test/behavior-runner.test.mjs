import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { analyzeTrace } from '../scripts/behavior-runner.mjs';

const at = ms => new Date(Date.UTC(2026, 11, 2) + ms).toISOString();
const event = (ms, type, data = {}) => ({ at: at(ms), event: type, ...data });
const command = (ms, id, verb) => event(ms, 'command', { id, verb, args: { password: 'sensitive' } });
const receipt = (ms, id, verb, status) => event(ms, 'action_result', { action: { id, verb, status, error: 'sensitive' } });
const frame = (ms, { day = 1, session = 'sensitive', shard = 'surface', lifecycle = 'in_game',
  hp = 150, hunger = 125, x = 0, player = {}, observation = {} } = {}) => event(ms, 'observation', {
  session, lifecycle, observation: {
    player: { name: 'sensitive', health: { current: hp }, hunger: { current: hunger }, sanity: { current: 150 },
      x, z: 0, controls_enabled: true, in_light: true, ...player },
    world: { day, shard, id: 'sensitive', server_name: 'sensitive' }, ...observation,
  },
});

function fixture(t, rows) {
  const dir = mkdtempSync(join(tmpdir(), 'dst-research-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const trace = join(dir, 'trace.jsonl');
  const lines = rows.map(r => JSON.stringify(r));
  writeFileSync(trace, lines.join('\r\n'));
  return { trace, replay: join(dir, 'replay.json'),
    offset: i => Buffer.byteLength(lines.slice(0, i).join('\r\n') + '\r\n') };
}

test('four-table runner counts terminal receipts and exports only sanitized live frames', t => {
  const { trace, replay } = fixture(t, [
    frame(0, { lifecycle: 'frontend' }),
    command(100, 'a', 'move_to'), frame(200, { player: { moving: true } }),
    receipt(400, 'a', 'move_to', 'failed'), frame(500, { hp: 145, hunger: 124 }),
    command(600, 'b', 'harvest'), frame(700, { observation: { inventory: { counts: { twigs: 0 } } } }),
    receipt(800, 'b', 'harvest', 'succeeded'),
    frame(900, { observation: { inventory: { counts: { twigs: 1, pickaxe: 1 } } } }),
    receipt(1000, 'internal', 'stop', 'cancelled'),
  ]);
  const report = analyzeTrace({ trace, replay, tier: 'validation' });
  const { execution, drains, milestones, scorecard } = report;
  assert.equal(execution.tier, 'validation');
  assert.equal(execution.observations, 5);
  assert.equal(execution.living_samples, 4);
  assert.equal(execution.commands, 2);
  assert.equal(execution.receipts, 3);
  assert.equal(execution.action_ok_pct, 50);
  assert.deepEqual(execution.non_stop, { succeeded: 1, failed: 1, cancelled: 0, total: 2 });
  assert.deepEqual(execution.by_verb.move_to, { commands: 1, succeeded: 0, failed: 1, cancelled: 0 });
  assert.equal(execution.by_verb.stop.cancelled, 1);
  assert.deepEqual(drains.find(d => d.activity === 'move_to').lost, { hp: 5, hunger: 1 });
  assert.equal(drains.find(d => d.activity === 'harvest').gained.twigs, 1);
  assert.equal(milestones[0].first_seen.pickaxe.at, at(900));
  assert.equal(scorecard[0].moving_s, 0.3);
  const frames = JSON.parse(readFileSync(replay));
  assert.equal(frames.length, 4);
  assert.deepEqual(frames[0], { t: Date.parse(at(200)), x: 0, z: 0, day: 1, shard: 'surface',
    hp: 150, hunger: 125, sanity: 150, verb: 'move_to', mode: 'command' });
  assert.doesNotMatch(JSON.stringify([report, frames]), /sensitive/);
  assert.throws(() => analyzeTrace({ trace, replay }), /EEXIST/);
});

test('internal stops cannot inflate action scores and defense stays distinct during a walk', t => {
  const { trace } = fixture(t, [
    command(0, 'a', 'move_to'), frame(100, { player: { moving: true } }),
    frame(500, { observation: { local_control: { encounter: { active: true } } } }),
    receipt(700, 'a', 'move_to', 'cancelled'), receipt(730, 'internal', 'stop', 'succeeded'),
    frame(800, { hp: 130 }), command(900, 'b', 'equip'), receipt(1100, 'b', 'equip', 'succeeded'),
  ]);
  const { execution, drains } = analyzeTrace({ trace });
  assert.equal(execution.action_ok_pct, 50);
  assert.equal(execution.resolved_ok_pct, 100);
  assert.equal(drains.find(d => d.mode === 'command').lost.hp, undefined);
  const defensive = drains.find(d => d.mode === 'defense');
  assert.equal(defensive.activity, 'move_to');
  assert.equal(defensive.lost.hp, 20);
});

test('idle windows exclude defense, threats, busy periods, stale telemetry and shard loads', t => {
  const { trace } = fixture(t, [
    frame(0), frame(1000), event(1500, 'task_started'), frame(2000), frame(3000), frame(4000), frame(5000),
    frame(6000, { observation: { local_control: { passage: { defense_owns_movement: true } } } }),
    frame(6500, { observation: { threats: [{}] } }),
    frame(7000, { player: { busy: true } }), frame(7500), event(8000, 'task_result'),
    frame(9500, { day: 2, hunger: 25 }),
    frame(10000, { session: 'other', day: 2, shard: 'caves', hp: 20 }),
    frame(11000, { session: 'other', day: 2, shard: 'caves', hp: 20 }),
  ]);
  const { execution, drains, scorecard } = analyzeTrace({ trace });
  assert.equal(execution.observed_s, 8.5);
  assert.equal(execution.clear_idle_s, 7);
  assert.equal(execution.idle_outside_tasks_s, 3);
  assert.equal(execution.idle_over_5s, 1);
  assert.equal(execution.excess_over_5s, 1);
  assert.equal(execution.longest_idle[0].seconds, 6);
  assert.equal(execution.gaps, 1);
  assert.equal(scorecard[0].defense_s, 0.5);
  assert.deepEqual(scorecard.map(s => [s.day, s.shard, s.observed_s]), [[1, 'surface', 7.5], [2, 'surface', 0], [2, 'caves', 1]]);
  assert.ok(drains.every(d => !d.lost.hp && !d.lost.hunger));
});

test('the Guardian marker and dead creatures never count as a living approach, death is terminal once', t => {
  const guardian = { prefab: 'minotaur', target_id: '3', dead: false, guardian_approach: true };
  const observation = { local_control: { revoked_reason: 'Manual mouse input took control' },
    medallion_markers: [{}], terrain: { terrain_type: 'BRICK' }, structures: [{ prefab: 'dropperweb' }] };
  const { trace } = fixture(t, [
    frame(0, { shard: 'caves', observation }),
    frame(300, { shard: 'caves', observation: { ...observation, mobs: [{ ...guardian, dead: true }] } }),
    frame(600, { shard: 'caves', observation: { mobs: [guardian] } }),
    frame(800, { shard: 'caves', lifecycle: 'ghost' }), frame(900, { shard: 'caves', lifecycle: 'ghost' }),
    frame(1000, { session: 'rollback', shard: 'caves', observation: { mobs: [{ ...guardian, guardian_approach: false }] } }),
  ]);
  const { execution, milestones, scorecard } = analyzeTrace({ trace });
  assert.equal(execution.ghost_sessions, 1);
  assert.equal(execution.manual_takeover_rate, 0.5);
  assert.equal(milestones.length, 2);
  assert.equal(milestones[0].first_seen.brick_footing.at, at(0));
  assert.equal(milestones[0].first_seen.seen_dropperweb.at, at(0));
  assert.equal(milestones[0].first_seen.seen_minotaur.at, at(600));
  assert.equal(milestones[0].first_seen.living_guardian.at, at(600));
  assert.equal(milestones[1].first_seen.seen_minotaur.at, at(1000));
  assert.equal(milestones[1].first_seen.living_guardian, undefined);
  assert.deepEqual(scorecard.map(row => [row.leg, row.map, row.ghost]), [[1, 1, true], [2, 1, false]]);
});

test('replay distinguishes a sighting, connection, pursuit and hostile windup without leaking target IDs', t => {
  const mob = { prefab: 'minotaur', target_id: 'sensitive', distance: 14, dead: false };
  const row = (t, changes, target_id) => frame(t, { shard: 'caves', observation: {
    mobs: [{ ...mob, ...changes }], local_control: { trace: [{ event: 'attack_commit', target_id }] },
  } });
  const connected = { guardian_approach: true, targeting_player: true };
  const { trace, replay } = fixture(t,[row(0,{attacking:true},'other'),row(250,connected,'other'),
    row(500,{...connected,attacking:true},mob.target_id),row(750,connected,mob.target_id)]);
  const report = analyzeTrace({ trace,replay });
  const frames = JSON.parse(readFileSync(replay));
  assert.deepEqual(frames.map(r=>r.first), [['underground','seen_minotaur'],['living_guardian'],undefined,undefined]);
  assert.deepEqual(frames[1].guardian, { connected: true, targeting: true, attacking: false, distance: 14 });
  assert.deepEqual(frames.map(r=>r.guardian.attacking), [true,false,true,false]);
  assert.equal(report.milestones[0].first_seen.guardian_animation.at, at(0));
  assert.deepEqual(frames.map(r=>!!r.windup), [false,false,true,false]);
  assert.equal(report.milestones[0].first_seen.guardian_windup.at, at(500));
  assert.doesNotMatch(JSON.stringify([frames,report]), /sensitive/);
});

test('replay shows proven crafts and only harvests linked to the same house drops', t => {
  const pair = (ms,verb,args,result,status='succeeded') => [
    {...command(ms,'a'+ms,verb),args},
    event(ms+1,'action_result',{action:{id:'a'+ms,verb,status,result}}),
  ];
  const lab = {recipe:'researchlab'}, rope = {recipe:'rope'};
  const product = {product:'pigskin',gained:1,count:2};
  const drops = ['pigskin','cutstone','boards'].map((prefab,i)=>({target_id:'private'+i,prefab}));
  const work = {action:'HAMMER',depleted:true,drops,target_id:'house'};
  const {trace,replay} = fixture(t,[
    frame(0), ...pair(5,'precraft',lab,{...lab,product:'researchlab',buffered:true}),
    ...pair(10,'work',{target_id:'house'},work),
    ...pair(20,'harvest',{target_id:'unrelated'},product),
    ...pair(30,'harvest',{target_id:'private0'},product,'failed'),
    ...pair(40,'harvest',{target_id:'private0'},product),
    ...pair(50,'harvest',{target_id:'private0'},product),
    ...pair(60,'craft',lab,{...lab,product:'researchlab',built:true,target_id:'private4'}),
    ...pair(70,'craft',rope,{...rope,product:'rope',gained:0}),
    ...pair(80,'craft',rope,{...rope,product:'rope',gained:1}),
    ...pair(90,'craft',rope,{...rope,product:'private5',gained:1}), frame(100),
    frame(110,{session:'new'}), ...pair(120,'harvest',{target_id:'private1'},{...product,product:'cutstone'}), frame(130),
  ]);
  analyzeTrace({trace,replay});
  const frames = JSON.parse(readFileSync(replay));
  const time = n => Date.parse(at(n));
  assert.deepEqual(frames.flatMap(r=>r.orders??[]),[
    {t:time(6),type:'buffer'}, {t:time(11),type:'salvage'},
    {t:time(41),type:'pickup',product:'pigskin',count:2},
    {t:time(61),type:'craft',product:'researchlab'}, {t:time(81),type:'craft',product:'rope'},
  ]);
  assert.doesNotMatch(JSON.stringify(frames),/sensitive|private/);
});

test('replay keeps route orders and matching stop receipts at dispatch times without copying task payloads', t => {
  const start = (ms,goal) => event(ms,'task_started',{task:{goal:{...goal,extra:'sensitive'}}});
  const {trace,replay} = fixture(t,[
    frame(0), start(10,{type:'travel',waypoints:[{x:9,z:1}]}), frame(40),
    start(60,{type:'labyrinth',x:-2,z:0}), frame(100),
    start(120,{type:'labyrinth'}), command(135,'check','stop'),
    receipt(140,'internal','stop','succeeded'), receipt(160,'check','stop','failed'), frame(200),
    start(220,{type:'labyrinth',x:'sensitive',z:1}), frame(240),
    start(260,{type:'labyrinth'}), frame(300,{session:'different'}),
  ]);
  analyzeTrace({trace,replay});
  const frames = JSON.parse(readFileSync(replay));
  const time = ms => Date.parse(at(ms));
  assert.deepEqual(frames.flatMap(r=>r.orders??[]),[
    {t:time(10),type:'travel',count:1}, {t:time(60),type:'lane',x:-2,z:0},
    {t:time(120),type:'maze'}, {t:time(135),type:'stop'}, {t:time(160),type:'receipt',status:'failed'},
  ]);
  assert.doesNotMatch(JSON.stringify(frames),/sensitive|check|internal|waypoints/);
});

test('the first active Guardian windup precedes the completed encounter history', t => {
  const mob = { prefab:'minotaur', target_id:'boss-id', dead:false, guardian_approach:true, attacking:false };
  const cue = { event:'attack_commit', target_id:mob.target_id };
  const row = (time, local_control) => frame(time, { shard:'caves', observation:{ mobs:[mob], local_control } });
  const { trace, replay } = fixture(t, [
    row(0, { encounter:{ trace:[{...cue,target_id:'other'}] } }),
    row(250, { trace:[], encounter:{ active:true, trace:[cue] } }),
    row(500, { trace:[cue] }),
  ]);
  const report = analyzeTrace({ trace, replay });
  const frames = JSON.parse(readFileSync(replay));
  assert.equal(report.milestones[0].first_seen.guardian_windup.at, at(250));
  assert.equal(report.milestones[0].first_seen.guardian_animation, undefined);
  assert.deepEqual(frames.map(r=>!!r.windup), [false,true,false]);
  assert.doesNotMatch(JSON.stringify([frames,report]), /boss-id/);
});

test('transfers into beard storage are not charged as food consumption', t => {
  const { trace } = fixture(t, [
    command(0, 'a', 'beard_transfer'),
    frame(100, { observation: { inventory: { counts: { meat: 2 } } } }),
    receipt(200, 'a', 'beard_transfer', 'succeeded'),
    frame(300, { observation: { inventory: { counts: {}, beard: { counts: { meat: 2 } } } } }),
  ]);
  assert.deepEqual(analyzeTrace({ trace }).drains[0].lost, {});
});

test('binary seeking respects UTF-8, duplicate timestamps, byte boundaries and an exclusive upper time', t => {
  const rows = Array.from({ length: 48 }, (_, i) => frame(i * 100, { observation: { details: '雪'.repeat(25000) } }));
  rows.splice(38, 0, command(3800, 'a', 'work'));
  const { trace, offset } = fixture(t, rows);
  const partial = analyzeTrace({ trace, from: at(3800), to: at(4000) }).execution;
  assert.equal(partial.living_samples, 2);
  assert.equal(partial.commands, 1);
  assert.equal(partial.window.first_byte, offset(38));
  assert.equal(partial.window.next_byte, offset(41));
  assert.equal(analyzeTrace({ trace, offset: partial.window.next_byte }).execution.living_samples, 8);
  assert.equal(analyzeTrace({ trace, offset: partial.window.next_byte + 150 }).execution.living_samples, 7);
  assert.throws(() => analyzeTrace({ trace, from: at(4000), to: at(3800) }), /later/);
  assert.throws(() => analyzeTrace({ trace, from: 'not UTC' }), /timestamp/);
  assert.throws(() => analyzeTrace({ trace, from: at(5000) }), /No living/);
});

test('bad input fails without quoting any part of the offending record', t => {
  const { trace } = fixture(t, [frame(0)]);
  writeFileSync(trace, 'sensitive text');
  assert.throws(() => analyzeTrace({ trace }), /^Error: Invalid trace JSON or UTC time at byte 0\.$/);
});
