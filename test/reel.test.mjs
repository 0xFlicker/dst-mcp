import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { loadEdit, validateCut } from '../scripts/reel/edit.mjs';
import { edgeFrames } from '../scripts/reel/boundaries.mjs';
import { junction } from '../scripts/reel/junction.mjs';
import { meterEvents } from '../scripts/reel/vitals.mjs';
import { movement } from '../scripts/reel/paths.mjs';
import { selectMoments } from '../scripts/reel/scout.mjs';
import { clockOrigin, openingBag, recordedTrack, sampleAt } from '../scripts/reel/track.mjs';
import { checkRace, openingTimes } from '../scripts/reel/opening.mjs';
import { fightState, matchDuel } from '../scripts/reel/combat.mjs';
import { timing } from '../scripts/reel/cadence.mjs';
import { measureLoop } from '../scripts/reel/field.mjs';
import { survey } from '../scripts/reel/survey.mjs';

const origin = Date.parse('2026-12-19T10:10:00Z');
function fixture(t) {
  const root = mkdtempSync(join(tmpdir(), 'dst-edit-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const trace = join(root, 'game.jsonl');
  writeFileSync(join(root, 'clock.jsonl'), JSON.stringify({
    utc: new Date(origin + 712).toISOString(), recording: { outputDuration: 712 }
  }) + '\n');
  const rows = [0, 250, 500, 750, 1000, 1250].map((dt, i) => ({
    at: new Date(origin + dt).toISOString(), event: 'observation', session: 'private-id', lifecycle: 'in_game',
    observation: {
      world: { id: 'private-world', shard: 'caves', day: 9, server_name: 'private-cluster' },
      player: { name: 'private-name', x: i, z: 0, health: { current: i < 3 ? 150 : 144 },
        hunger: { current: 90 }, sanity: { current: 42 } },
      terrain: { web: i === 2 },
      inventory: { counts: { meat: i >= 4 ? 1 : 0 },
        items: [{ prefab: 'lantern', location: 'equipped', percent: .36 }] },
      mobs: [
        { prefab: 'monkey', target_id: 'private-dead', x: i, z: 2, dead: true, targeting_player: true },
        { prefab: 'monkey', target_id: 'private-alive', x: i + 2, z: 5, targeting_player: i===1 || i===2 }
      ]
    }
  }));
  writeFileSync(trace, rows.map(r => JSON.stringify(r)).join('\r\n'));
  const samples = recordedTrack({ trace, origin, from: 0, duration: 1.25 });
  return { root, trace, samples };
}

test('recording clock is relative to elapsed OBS time and rejects ambiguous clocks', t => {
  const { root } = fixture(t);
  const clock = 'clock.jsonl', start = new Date(origin).toISOString();
  assert.equal(clockOrigin({ clock }, root), origin);
  assert.equal(clockOrigin({ start }, root), origin);
  assert.throws(() => clockOrigin({ start, clock }, root), /one start/);
  writeFileSync(join(root, clock), JSON.stringify({ utc: start, recording: { outputDuration: 8, outputPaused: true } }));
  assert.throws(() => clockOrigin({ clock }, root), /unpaused/);
});

test('only positions interpolate and a corpse retaining its last target does not count', t => {
  const { samples } = fixture(t);
  assert.doesNotMatch(JSON.stringify(samples), /private/);
  assert.equal(samples[1].mobs.length, 1);
  const mid = sampleAt(samples, .125);
  assert.equal(mid.x, .5);
  assert.equal(mid.mobs[0].x, 2.5);
  assert.equal(mid.mobs[0].chasing, false);
  assert.equal(mid.lantern, 36);
  assert.equal(sampleAt(samples, .74).hp, 150);
  assert.equal(sampleAt(samples, .75).hp, 144);
  assert.equal(sampleAt(samples, .99).meat, 0);
  assert.equal(sampleAt(samples, 1).meat, 1);
  assert.equal(sampleAt(samples, 3), null);
});

test('route length uses both axes, includes turns and refuses gaps and shard changes', t => {
  const { samples } = fixture(t);
  assert.equal(movement(samples, .125, 1).distance, 4);
  const turn = [{ ...samples[0] }, { ...samples[1], x: 3, z: 4 }, { ...samples[2], x: 0 }];
  assert.equal(movement(turn, 0, .5).distance, 10);
  assert.throws(() => movement([samples[0], samples.at(-1)], 0, 1.25), /Discontinuous/);
  turn[1].leg = 2;
  assert.throws(() => movement(turn, 0, .5), /Discontinuous/);
  assert.throws(() => movement(samples, -.5, .5), /Missing/);
});

test('scouting reports contacts, web, inventory and damage, keeping separate attempts apart', t => {
  const { samples } = fixture(t);
  const retry = samples.map(f => ({ ...f, t: f.t + 1.5, leg: 2 }));
  const takes = selectMoments([...samples, ...retry], 3);
  assert.equal(takes.length, 2);
  assert.equal(takes[0].contact, .25);
  assert.equal(takes[0].hpLost, 6);
  assert.equal(takes[0].peak, 1);
  assert.equal(takes[0].webAt, .5);
  assert.equal(takes[0].meatGained, 1);
  assert.equal(takes[1].contact, 1.75);
});

test('edit checks run without the renderer, original recordings stay unchanged', t => {
  const { root, trace } = fixture(t);
  const input = join(root,'project.json'), video = join(root,'one.mp4');
  writeFileSync(video, '');
  const clip = { source: 'one', at: 0, seconds: 1 };
  writeFileSync(input, JSON.stringify({
    sources: { one: { file: 'one.mp4', clock: 'clock.jsonl' } },
    chapters: [{ name: 'hunt', clips: [clip, { ...clip, speed: 2, seconds: .5 }] }]
  }));
  const [ch] = loadEdit(input, { media: root, trace }).chapters;
  assert.equal(ch.duration, 1.5);
  assert.equal(ch.clips[1].offset, 1);
  assert.equal(ch.clips[1].evidence.end.hp, 144);
  assert.ok(existsSync(video));
  assert.throws(() => validateCut({ ...clip, center: [1, 0] }), /Crop/);
  assert.throws(() => validateCut({ ...clip, speed: 3 }), /1x/);
  assert.throws(() => validateCut({ ...clip, captions: [[0, .9, 'a'], [.8, 1, 'b']] }), /caption/);
});

test('boundary pairs include both sides of each cut and the final decoded index', () => {
  assert.deepEqual(edgeFrames(4068,60,[31.4,32,4.4]), [0,1883,1884,3803,3804,4067]);
  assert.deepEqual(edgeFrames(6,30,[.1,.1]), [0,2,3,5]);
  assert.throws(()=>edgeFrames(4065,60,[31.4,32,4.4]),/expected 4068/);
  assert.throws(()=>edgeFrames(6,30,[.19]),/duration/);
});

test('the head slot and spare count change only on observed equipment updates', t => {
  const { trace }=fixture(t);
  const lines=readFileSync(trace,'utf8').trim().split(/\r?\n/).map(line=>JSON.parse(line));
  for(const [i,line] of lines.entries()){
    const v=line.observation.inventory;
    v.equipped={head:{prefab:['footballhat','bat_boss','footballhat','bat_boss','slurper','private-head'][i]}};
    if(i<2) v.items.push({prefab:'footballhat',location:'inventory'});
    if(i===0||i===2) v.items.push({prefab:'footballhat',location:'equipped'});
    v.counts.cutlichen=i===0?2:1;
  }
  writeFileSync(trace,lines.map(r=>JSON.stringify(r)).join('\n')+'\n');
  const samples=recordedTrack({trace,origin,from:0,duration:1.25});
  assert.doesNotMatch(JSON.stringify(samples),/private/);
  assert.equal(sampleAt(samples,.24).head,'footballhat');
  assert.equal(sampleAt(samples,.25).head,'bat_boss');
  assert.equal(sampleAt(samples,.3).lichen,1);
  assert.deepEqual(samples.map(s=>s.spareHelmets),[1,1,0,0,0,0]);
  assert.equal(sampleAt(samples,1).head,'slurper');
});

test('meter changes skip gaps and do not infer lichen from a sanity loss alone', () => {
  const track=[
    {t:0,leg:1,hunger:126,sanity:8,lichen:5},
    {t:.25,leg:1,hunger:139,sanity:3,lichen:4},
    {t:.5,leg:1,hunger:139,sanity:2,lichen:4},
    {t:4,leg:1,hunger:121,sanity:20,lichen:4},
    {t:4.2,leg:2,hunger:110,sanity:0,lichen:4},
    {t:4.5,leg:2,hunger:110,sanity:15,lichen:4}
  ];
  assert.deepEqual(meterEvents(track),[
    {t:.25,leg:1,hunger:13,sanity:-5,lichen:true},
    {t:4.5,leg:2,hunger:0,sanity:15,lichen:false}
  ]);
});

test('the scout can find a worn bat, low-sanity meal and rebound without combat flags', t => {
  const {samples}=fixture(t);
  const quiet=samples.map((s,i)=>({
    ...s,mobs:[],hp:125,meat:0,head:i<2?'bat_boss':'footballhat',spareHelmets:i<2?1:0,
    lichen:i<2?5:4,hunger:i<2?126:139,sanity:[8,8,3,1,0,15][i]
  }));
  const [take]=selectMoments(quiet,1.5);
  assert.deepEqual(take.attachments,[{at:0,head:'bat_boss',spares:1}]);
  assert.equal(take.sanityEmptyAt,1);
  assert.deepEqual(take.sanityChanges,[
    {at:.5,delta:-5,sanity:3,hunger:139,lichen:true},
    {at:1.25,delta:15,sanity:15,hunger:139,lichen:false}
  ]);
});

test('junction splits use the nearest recorded pass and the first subsequent sighting', t => {
  const {samples}=fixture(t);
  const chart={pin:[2.3,0],world:6};
  const retry=samples.map((s,i)=>({...s,t:s.t+10,guardian:i===1||i>=4}));
  const routes=new Map([['lost',samples],['found',retry]]);
  const {passes}=junction(chart,routes,new Map());
  assert.equal(passes[0].arrived,false);
  assert.equal(passes[1].start.t,10.5);
  assert.equal(passes[1].end.t,11);
  assert.throws(()=>junction({...chart,pin:[3,8]},routes,new Map()),/one unit/);
  retry[2].leg=2;
  assert.throws(()=>junction(chart,routes,new Map()),/Discontinuous/);
});

test('a broken axe cannot complete a kit, and changing hands is not a second axe', () => {
  const held={hand:{prefab:'axe'}};
  const track=[
    {}, openingBag({counts:{axe:1},equipped:held}), openingBag({equipped:held}),
    {pickaxe:1,torch:1}, {pickaxe:1,axe:1,torch:1}
  ].map((bag,i)=>({bag,fresh:i===0,leg:1,day:1,t:2+i*.25,mobs:[]}));
  assert.deepEqual(openingTimes(track,2),{axe:.25,axes:[.25,1],pickaxe:.75,torch:.75,pair:.75,kit:1});
  assert.equal(track[1].bag.axe,1);
  track[4].leg=2;
  assert.equal(openingTimes(track,2).kit,undefined);
  assert.throws(()=>openingTimes(track,2.25),/empty/);
});

test('both lanes in a fast cut keep the same elapsed time since control', t => {
  const {root,trace}=fixture(t);
  const data=readFileSync(trace,'utf8').split('\r\n').map((line,i)=>{
    const e=JSON.parse(line),o=e.observation;
    o.world.day=1;
    Object.assign(o.player,{prefab:'wilson',controls_enabled:true});
    o.inventory.items=i?[{prefab:'axe'}]:[];
    o.inventory.counts={axe:i?1:0};
    return JSON.stringify(e);
  });
  writeFileSync(trace,data.join('\n'));
  const file=join(root,'cut.json');
  writeFileSync(join(root,'race.mp4'),'');
  const clip={source:'run',at:.25,trailFrom:0,lane:'A',graphic:'race',seconds:.2,speed:4,
    right:{source:'run',at:.25,trailFrom:0,lane:'B'}};
  writeFileSync(file,JSON.stringify({sources:{run:{file:'race.mp4',clock:'clock.jsonl'}},
    chapters:[{name:'race',clips:[clip]}]}));
  const [parsed]=loadEdit(file,{media:root,trace}).chapters[0].clips;
  assert.equal(parsed.right.speed,4);
  assert.equal(parsed.right.splits.axe,.25);
  assert.throws(()=>checkRace({...parsed,right:{...parsed.right,at:.5}}),/equal elapsed/);
  assert.throws(()=>validateCut({...clip,graphic:'arrival'},true),/1x/);
});

test('a field survey de-duplicates deposits, skips jumps and distinguishes a sighting from an item', t => {
  const {trace}=fixture(t);
  const rows=readFileSync(trace,'utf8').split('\r\n').map((s,i)=>{
    const e=JSON.parse(s),o=e.observation;
    Object.assign(o.world,{day:1,shard:'surface'});
    Object.assign(o.player,{prefab:'wilson',controls_enabled:true,x:i<3?i:100+i});
    o.inventory.items=[];
    o.inventory.counts=i<4?{}:{goldnugget:1};
    o.targets=[{target_id:String(i),prefab:'rock2',x:5,z:2,products:['goldnugget']}];
    o.structures=i>1?[{prefab:'researchlab'}]:[];
    return JSON.stringify(e);
  });
  writeFileSync(trace,rows.join('\n'));
  const result=survey({trace,origin,from:0,seconds:1.3});
  assert.deepEqual(result.rocks,[[5,2,0]]);
  assert.deepEqual(result.first,{scienceSeen:.5,goldnugget:1});
  assert.equal(result.trail.at(-1).distance,4);
  assert.equal(result.trail[3].break,true);
  assert.throws(()=>measureLoop(result.trail,0,1),/Discontinuous/);
  assert.doesNotMatch(JSON.stringify(result),/private/);
});

test('a return crossing measures path length and straight-line displacement separately',()=>{
  const p=[{t:0,x:0,z:0},{t:.25,x:3,z:4},{t:.5,x:0,z:0}];
  const result=measureLoop(p,0,.5);
  assert.equal(result.distance,10);
  assert.equal(result.displacement,0);
  assert.throws(()=>measureLoop(p,0,.35),/observed/);
});

const trial = {
  title:'NORMAL', tone:'red', source:'one', opponent:'spider', clock:'impact',
  zero:10, seconds:4, hp:150, damage:[[1.8,146]], kills:[1,4], hits:[0,1,2.5,4]
};

test('fight counters wait for their cue, preserve tied swings and stop at the encounter end',()=>{
  assert.equal(fightState(trial,-.01).hits,0);
  assert.equal(fightState(trial,0).hits,1);
  assert.equal(fightState(trial,1.79).hp,150);
  assert.deepEqual(fightState(trial,1.8),{t:1.8,done:false,hits:2,last:1,kills:1,hp:146,wounds:1});
  assert.deepEqual(fightState(trial,6),{t:4,done:true,hits:4,last:4,kills:2,hp:146,wounds:1});
  assert.equal(fightState({...trial,clock:'order',hits:[.9,1.5,1.5]},1.5).hits,3);
});

test('duels align both lanes to the same cue and only replace a completed lane',()=>{
  const pair={a:trial,b:{...trial,source:'two',tone:'jade',zero:21}};
  const left={source:'one',encounter:'a',at:9};
  const right={source:'two',encounter:'b',at:20};
  const clip={...left,right,mode:'gap'};
  matchDuel(clip,pair);
  assert.equal(clip.match,pair.a);
  assert.equal(clip.right.match,pair.b);
  for (const b of [{clock:'order'},{opponent:'beefalo'},{zero:21.5}])
    assert.throws(()=>matchDuel({...left,right:{...right}},{...pair,b:{...pair.b,...b}}),/Align/);
  assert.throws(()=>matchDuel({...left,peer:'b',at:13.99},pair),/Align/);
  const final={...left,peer:'b',at:14};
  matchDuel(final,pair);
  assert.equal(final.finished,pair.b);
  assert.throws(()=>matchDuel({...clip,peer:'b'},pair),/live or finished/);
  assert.throws(()=>matchDuel({...clip,mode:'window',window:[2,1]},pair),/window/);
  assert.throws(()=>matchDuel({...clip,mode:'tools'},pair),/survival/);
  assert.throws(()=>matchDuel({...clip},{...pair,a:{...trial,kills:[4]}}),/after the first kill/);
  for (const patch of [{source:'other'},{hits:[0,3,2]},{damage:[[5,135]]},{hits:[.4,1]}])
    assert.throws(()=>matchDuel({...left},{a:{...trial,...patch}}),/evidence/);
});

test('an accelerated duel pulls tool wear and equipped items from the correct recording',t=>{
  const {root,trace}=fixture(t);
  const lines=readFileSync(trace,'utf8').split(/\r?\n/).map(line=>{
    const e=JSON.parse(line);
    e.observation.inventory={counts:{hammer:1},items:[{prefab:'hammer',percent:.8889}],
      equipped:{hands:{prefab:'hammer'}}};
    return JSON.stringify(e);
  });
  writeFileSync(trace,lines.join('\n'));
  writeFileSync(join(root,'test.mp4'),'');
  const clip={source:'one',at:0,seconds:.5,speed:2,graphic:'duel',encounter:'a',
    right:{source:'one',at:0,encounter:'b'}};
  const e={...trial,zero:0,clock:'order',opponent:'tallbird'};
  const file=join(root,'edit.json');
  writeFileSync(file,JSON.stringify({sources:{one:{file:'test.mp4',clock:'clock.jsonl'}},
    encounters:{a:e,b:{...e,tone:'jade'}},chapters:[{name:'bird',clips:[clip]}]}));
  const shot=loadEdit(file,{media:root,trace}).chapters[0].clips[0];
  assert.equal(shot.right.speed,2);
  assert.equal(shot.right.match.tone,'jade');
  assert.equal(shot.track[0].hand,'hammer');
  assert.deepEqual(shot.track[0].wear,{hammer:89});
});

test('the cadence chart measures the full fight and counts only the chosen opening',()=>{
  const e={...trial,opponent:'beefalo',seconds:5,hits:[0,1.6,2,2.5,4.5],
    starts:[-.25,1.35,1.75,2.25,4.25],cooldown:.4,axes:[0,1,0,1,0],
    changes:[[.2,1],[1.7,0],[2.1,1],[2.6,0]]};
  const window=[1.4,2.5];
  const chart=timing(e,window);
  assert.equal(chart.spacing,1.05);
  assert.deepEqual(chart.volley.map(h=>h.axe),[1,0,1]);
  assert.throws(()=>timing({...e,changes:[]},window),/equipped axes/);
  assert.throws(()=>timing({...e,cooldown:.5},window),/cooldown/);
  assert.throws(()=>timing(e,[2.8,3.4]),/one to seven/);
  const clip={source:'one',at:11,mode:'cadence',encounter:'a',series:['a','b','c'],window};
  const rounds={a:e,b:{...e,zero:50},c:{...e,zero:60}};
  matchDuel(clip,rounds);
  assert.equal(clip.rounds.length,3);
  assert.throws(()=>matchDuel({...clip,speed:2},rounds),/real-time/);
  assert.throws(()=>matchDuel({...clip,summary:true},rounds),/real-time/);
  assert.throws(()=>matchDuel({...clip},{...rounds,c:{...e,cooldown:.35}}),/same opponent/);
});
