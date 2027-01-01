import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { unzipSync } from 'fflate';
import fengari from 'fengari';
import { gameContents } from '../scripts/paths.mjs';
import { createNavigation, observeNavigation, snapshotNavigation, restoreNavigation } from '../src/navigation.mjs';

const { lua, lauxlib, lualib, to_luastring, to_jsstring } = fengari;
const project = fileURLToPath(new URL('../', import.meta.url));

function runHarness(t, additionalHarness) {
  // The launcher deliberately supports only native macOS/Windows. The Lua
  // harness can also read an explicitly selected installation mounted in WSL.
  if (!['darwin', 'win32'].includes(process.platform) && !process.env.DST_GAME_DIR) {
    t.skip('Local integration requires installed DST; set DST_GAME_DIR to its Steam installation directory');
    return;
  }
  const contents = ['darwin', 'win32'].includes(process.platform)
    ? gameContents()
    : process.env.DST_GAME_DIR;
  const archive = join(contents, 'data/databundles/scripts.zip');
  if (!existsSync(archive)) {
    assert.equal(process.env.DST_GAME_DIR, undefined,
      `DST_GAME_DIR does not resolve to an installed DST scripts.zip: ${archive}`);
    t.skip('Local integration requires installed DST; set DST_GAME_DIR to its Steam installation directory');
    return;
  }

  // Read the owning game installation without copying licensed game source into
  // this project. The Node ZIP reader needs no separate Python installation.
  const entries = unzipSync(readFileSync(archive), {
    filter: entry => ['scripts/json.lua', 'scripts/screens/redux/scrapbookdata.lua'].includes(entry.name),
  });
  assert.ok(entries['scripts/json.lua'], `Missing scripts/json.lua in ${archive}`);
  const jsonSource = Buffer.from(entries['scripts/json.lua']).toString('utf8');

  const state = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(state);
  try {
    for (const [name, source] of [
      ['DST_JSON_SOURCE', jsonSource],
      ['DST_SCRAPBOOK_SOURCE', Buffer.from(entries['scripts/screens/redux/scrapbookdata.lua']).toString('utf8')],
      ['DST_MOD_SOURCE', readFileSync(join(project, 'mod/modmain.lua'), 'utf8')],
      ['DST_MOD_INFO', readFileSync(join(project, 'mod/modinfo.lua'), 'utf8')],
      ['DST_CONTROL_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/control.lua'), 'utf8')],
      ['DST_CATALOG_DATA_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/catalog_data.lua'), 'utf8')],
      ['DST_RUINS_ACTIONS_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ruins_actions.lua'), 'utf8')],
      ['DST_AG_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ag_host.lua'), 'utf8')],
      ['DST_COMBAT_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/combat_host.lua'), 'utf8')],
      ['DST_NATIVE_RL_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/native_rl_host.lua'), 'utf8')],
      ['DST_COOKING_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/cooking.lua'), 'utf8')],
    ]) {
      lua.lua_pushstring(state, to_luastring(source));
      lua.lua_setglobal(state, to_luastring(name));
    }

    for (const harness of ['test/mod-sandbox.lua', ...(additionalHarness ? [additionalHarness] : [])]) {
      const status = lauxlib.luaL_dostring(state,
        to_luastring(readFileSync(join(project, harness), 'utf8')));
      assert.equal(status, lua.LUA_OK, status === lua.LUA_OK
        ? undefined
        : `${harness}: ${to_jsstring(lua.lua_tolstring(state, -1))}`);
    }

    lua.lua_getglobal(state, to_luastring('TEST_PAYLOADS'));
    const packets = [];
    const count = lua.lua_rawlen(state, -1);
    for (let index = 1; index <= count; index++) {
      lua.lua_rawgeti(state, -1, index);
      packets.push(JSON.parse(to_jsstring(lua.lua_tolstring(state, -1))));
      lua.lua_pop(state, 1);
    }

    return packets;
  } finally {
    lua.lua_close(state);
  }
}

test('the native cookpot verifies four deposited ingredients, one Cook request, and the harvested meatballs', t => {
  runHarness(t, 'test/mod-cooking.lua');
});

test('mod starts in a restricted Lua environment and emits valid external JSON', t => {
  const packets = runHarness(t);
  if (!packets) return;
  assert.ok(packets.length >= 6, 'Expected frontend and in-world exchanges');
  assert.deepEqual(packets[0].results, []);
  assert.ok(packets.every(packet => Array.isArray(packet.results)));
  assert.ok(packets.every(packet => !packet.observation.observation_failed));
  assert.ok(packets.every(packet => Array.isArray(packet.observation.map_samples)
    && Array.isArray(packet.observation.fog_frontiers)));
  assert.ok(packets.some(packet => packet.observation.player?.name === 'Wilson\'s "survivor"\n第二'));
  assert.ok(packets.some(packet => packet.results.some(result =>
    result.id === 'choose' && result.status === 'succeeded')));
});

test('survival commands require replicated outcomes and preserve cancellation and deduplication', t => {
  const packets = runHarness(t, 'test/mod-gameplay.lua');
  if (!packets) return;
  assert.ok(packets.every(packet => Array.isArray(packet.results)));
  assert.ok(packets.every(packet => !packet.observation.observation_failed));
  assert.ok(packets.some(packet => packet.observation.world?.id === 'test-world-save-a'
    && packet.observation.fog_frontiers.length === 16));
  assert.ok(packets.some(packet => packet.observation.world?.id === 'test-world-save-b'
    && packet.observation.world.shard === 'caves'));
  const preyLookout = packets.find(packet => packet.observation.targets.some(target =>
    target.target_id === '2424' && target.approach?.reachable));
  const rememberedPrey = observeNavigation(createNavigation(), preyLookout.observation);
  assert.ok(rememberedPrey.resources.every(target => target.products.includes('meat') && target.approach_reachable));
  const savedLookout = snapshotNavigation(rememberedPrey);
  assert.ok(savedLookout.resources.every(target => target.target_id.startsWith('hint:')));
  const reacquiredPrey = packets.find(packet => packet.observation.targets.some(target =>
    target.target_id === '2426' && target.approach?.reachable));
  const freshLookout = observeNavigation(restoreNavigation(savedLookout), reacquiredPrey.observation);
  assert.deepEqual(freshLookout.resources.map(target => target.target_id).sort(), ['2426', '2427']);
  assert.ok(freshLookout.resources.every(target => target.approach_reachable));
  for (const id of ['equip-proof', 'eat-proof', 'craft-proof', 'skill-gold-proof', 'work-proof', 'structure-proof', 'juicy-harvest', 'recover-backpack', 'butterfly-kill', 'wings-pickup', 'wings-healing', 'cancel-proof', 'inspect-independent-harvest']) {
    assert.ok(packets.some(packet => packet.results.some(result => result.id === id && result.status === 'succeeded')),
      `${id} must have a terminal success backed by simulated replica updates`);
  }
});
