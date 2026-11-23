import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, readFile, readdir, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { NavigationStore } from '../src/navigation-store.mjs';
import { GameBridge } from '../src/bridge.mjs';
import { createNavigation, observeNavigation, rememberCaveLink, snapshotNavigation, worldNavigationKey } from '../src/navigation.mjs';

async function fixture(t) {
  const directory = await mkdtemp(join(tmpdir(), 'dst-navigation-store-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  return { directory, path: join(directory, 'bridge', 'navigation.json') };
}

const key = (id, shard = 'surface') => worldNavigationKey({ id, shard });
function navigation(x = 0) {
  return observeNavigation(createNavigation(), {
    lifecycle: 'in_game', world: { id: 'save', shard: 'surface', day: 1 }, player: { x, z: 0 },
    terrain: { x, z: 0, tile: 4, road: true },
    map_samples: [{ x, z: 0, tile: 4, road: true, passable: true }],
    targets: [{ target_id: '992233', x: x + 5, z: 0, prefab: 'goldnugget', product: 'goldnugget', action: 'PICKUP' }],
  });
}

test('seed a stopped map with selected pre-checkpoint public landmark sightings only', async t => {
  const { path } = await fixture(t);
  const store = await NavigationStore.open(path);
  const world = { id:'save', shard:'surface', day:6, time:0.07 };
  const saved = observeNavigation(navigation(), { lifecycle:'in_game', player:{x:90,z:1}, world:{...world,time:0.4} });
  store.set(key('save'),saved);
  const when = '2026-11-18T04:57:52.519Z';
  const map = { name:'dst_map', at:when, value:{ world_key:key('save'), lifecycle:'in_game', session:'original', connected:true,
    nodes:[{id:12,x:56,z:132,grid:{x:56,z:132,min_x:40,max_x:60,min_z:132,max_z:140,entry_x:56,entry_z:132}},
      {id:13,x:500,z:500,grid:{x:500,z:500,min_x:492,max_x:500,min_z:500,max_z:508,entry_x:500,entry_z:500}}],
    structures:[{prefab:'researchlab2',x:55,z:132,target_id:'live-engine',anchor:12},
      {prefab:'pighouse',x:8,z:0,target_id:'live-house',action:'HAMMER'}], resources:[{prefab:'meat'}] } };
  const actor = { name:'dst_play_status', at:'2026-11-18T04:57:52.790Z', value:{ state:{ connected:true,session:'original',
    lifecycle:'in_game',observation:{world} } } };
  const seed = (m, o, clock=6.079) => store.seedCheckpointLandmarks(key('save'),clock,m,o,['researchlab2']);
  assert.throws(() => seed(map,actor,6.06), /exceeds/);
  assert.throws(() => seed({...map,at:'2026-11-18T04:58:13Z'},actor), /ordered public map/);
  assert.throws(() => seed({...map,value:{...map.value,world_key:key('save','caves')}},actor), /same shard/);
  assert.throws(() => seed({...map,value:{...map.value,session:'other-branch'}},actor), /same shard/);
  assert.equal(seed(map,actor),1);
  assert.equal(seed(map,actor),0);
  await store.close();
  const again=await NavigationStore.open(path);
  const restored=again.get(key('save'));
  assert.deepEqual(restored.structures,[{prefab:'researchlab2',x:55,z:132,target_id:'hint:structure:researchlab2:55:132',anchor:null}]);
  assert.deepEqual(restored.resources,snapshotNavigation(saved).resources);
  assert.deepEqual(restored.station_surveys,[{x:56,z:132,min_x:40,max_x:60,min_z:132,max_z:140}]);
  assert.deepEqual(restored.landmark_history,[{prefab:'researchlab2',x:55,z:132,clock:6.07,present:true}]);
  await again.close();
});

test('map memory reloads by native save and shard without retaining action authority', async t => {
  const { path } = await fixture(t);
  const store = await NavigationStore.open(path);
  const first = navigation();
  first.account_token = 'not-map-data';
  store.set(key('first'), first).set(key('first', 'caves'), navigation(40)).set(key('second'), navigation(80));
  first.nodes[0].x = 900;
  const returned = store.get(key('first'));
  returned.nodes[0].x = 800;
  assert.equal(store.get(key('first')).nodes[0].x, 0, 'Neither caller nor reader mutates the cached snapshot.');
  await store.close();
  const raw = await readFile(path, 'utf8');
  assert.equal(raw.includes('992233'), false, 'Native target IDs are reacquired after reload.');
  assert.equal(raw.includes('not-map-data'), false);
  // Windows uses inherited ACLs and does not report POSIX owner/group permissions.
  if (process.platform !== 'win32') assert.equal((await stat(path)).mode & 0o777, 0o600);
  const reloaded = await NavigationStore.open(path);
  assert.equal(reloaded.get(key('first')).nodes[0].x, 0);
  assert.equal(reloaded.get(key('first', 'caves')).nodes[0].x, 40);
  assert.equal(reloaded.get(key('second')).nodes[0].x, 80);
  assert.equal(reloaded.get(key('unknown')), undefined);
  assert.equal(reloaded.get(key('first')).resources[0].prefab, 'goldnugget');
  await reloaded.close();
});

test('recorded sinkhole and stairs reload in both maps without native entity IDs', async t => {
  const { path } = await fixture(t);
  const store = await NavigationStore.open(path);
  const link = {
    surface: { world_key: key('a'), shard: 'surface', prefab: 'cave_entrance_open', x: 33, z: -19 },
    caves: { world_key: key('b', 'caves'), shard: 'caves', prefab: 'cave_exit', x: -218, z: 507 },
  };
  const witnessed = { ...link, caves: { ...link.caves, target_id: '9654321' } };
  for (const endpoint of Object.values(link)) store.set(endpoint.world_key, rememberCaveLink(navigation(), witnessed));
  await store.close();
  assert.equal((await readFile(path, 'utf8')).includes('9654321'), false);
  const reloaded = await NavigationStore.open(path);
  for (const endpoint of Object.values(link)) assert.deepEqual(reloaded.get(endpoint.world_key).cave_links, [link]);
  await reloaded.close();
});

test('world cache retains at most eight recently changed saves', async t => {
  const { path } = await fixture(t);
  const store = await NavigationStore.open(path);
  for (let index = 0; index < 8; index++) store.set(key(String(index)), navigation(index * 10));
  store.set(key('0'), navigation(100));
  store.set(key('8'), navigation(80));
  assert.equal(store.get(key('1')), undefined);
  assert.equal(store.get(key('0')).nodes[0].x, 100);
  await store.close();
  assert.equal(JSON.parse(await readFile(path, 'utf8')).worlds.length, 8);
});

test('a replacement bridge reloads witnessed routes without adopting old action ownership', async t => {
  const { path } = await fixture(t);
  const frame = (session, x) => ({ session, seq: 1, lifecycle: 'in_game', results: [], observation: {
    lifecycle: 'in_game', player: { x, z: 0 }, world: { id: 'save', shard: 'surface', day: 1 },
  } });
  const firstStore = await NavigationStore.open(path);
  const first = new GameBridge({ navigationStore: firstStore });
  first.exchange(frame('first-transport', 0));
  first.command('move_to', { x: 4, z: 0 });
  await firstStore.close();
  const secondStore = await NavigationStore.open(path);
  const second = new GameBridge({ navigationStore: secondStore });
  const reply = second.exchange(frame('second-transport', 8));
  assert.deepEqual(second.tasks.navigation.nodes.map(node => node.x), [0, 8]);
  assert.equal(second.tasks.navigation.edges.length, 0, 'Missing observations cannot create a route between sessions.');
  assert.equal(reply.command, null);
  assert.equal(second.control().owner_id, null);
  await secondStore.close();
});

test('writes are throttled for five seconds and include the latest snapshot', async t => {
  const { path } = await fixture(t);
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const store = await NavigationStore.open(path);
  store.set(key('save'), navigation());
  t.mock.timers.tick(4999);
  await assert.rejects(stat(path), { code: 'ENOENT' });
  store.set(key('save'), navigation(4));
  t.mock.timers.tick(1);
  await store.pending;
  assert.equal(JSON.parse(await readFile(path, 'utf8')).worlds[0].navigation.nodes[0].x, 4);
  await store.close();
});

test('shutdown serializes an in-flight write and flushes the final dirty snapshot', async t => {
  const { directory, path } = await fixture(t);
  const store = await NavigationStore.open(path);
  store.set(key('save'), navigation());
  const firstWrite = store.flush();
  store.set(key('save'), navigation(8));
  await store.close();
  await firstWrite;
  assert.equal(JSON.parse(await readFile(path, 'utf8')).worlds[0].navigation.nodes[0].x, 8);
  assert.deepEqual(await readdir(join(directory, 'bridge')), ['navigation.json']);
  assert.throws(() => store.set(key('save'), navigation()), /closed/);
});

test('corrupt files, invalid spatial data and duplicate world keys fail clearly', async t => {
  const { directory, path } = await fixture(t);
  await mkdir(join(directory, 'bridge'));
  for (const contents of [
    '{invalid',
    JSON.stringify({ worlds: [{ key: key('save'), navigation: {} }] }),
    JSON.stringify({ worlds: [1, 2].map(() => ({ key: key('save'), navigation: snapshotNavigation(createNavigation()) })) }),
  ]) {
    await writeFile(path, contents);
    await assert.rejects(NavigationStore.open(path), /Cannot load witnessed map memory/);
  }
});

test('failed atomic writes are reported, retained, and do not leave temporary files', async t => {
  const { directory, path } = await fixture(t);
  const store = await NavigationStore.open(path);
  await mkdir(path, { recursive: true });
  store.set(key('save'), navigation());
  await assert.rejects(store.flush(), /Cannot persist witnessed map memory/);
  assert.throws(() => store.get(key('save')), /Cannot persist witnessed map memory/);
  assert.throws(() => store.set(key('save'), navigation(8)), /Cannot persist witnessed map memory/);
  assert.deepEqual(await readdir(join(directory, 'bridge')), ['navigation.json']);
  await assert.rejects(store.close(), /Cannot persist witnessed map memory/);
});

test('background write errors reach the configured fatal handler', async t => {
  const { path } = await fixture(t);
  t.mock.timers.enable({ apis: ['setTimeout'] });
  let report;
  const reported = new Promise(resolve => { report = resolve; });
  const store = await NavigationStore.open(path, { onError: report });
  await mkdir(path, { recursive: true });
  store.set(key('save'), navigation());
  t.mock.timers.tick(5000);
  const error = await reported;
  assert.match(error.message, /Cannot persist witnessed map memory/);
  await assert.rejects(store.close(), /Cannot persist witnessed map memory/);
});
