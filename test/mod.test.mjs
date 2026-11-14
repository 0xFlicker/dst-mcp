import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { unzipSync } from 'fflate';
import fengari from 'fengari';
import { gameContents } from '../scripts/paths.mjs';

const { lua, lauxlib, lualib, to_luastring, to_jsstring } = fengari;
const project = fileURLToPath(new URL('../', import.meta.url));

test('mod starts in a restricted Lua environment and emits valid external JSON', t => {
  const archive = join(gameContents(), 'data/databundles/scripts.zip');
  if (!existsSync(archive)) {
    assert.equal(process.env.DST_GAME_DIR, undefined,
      `DST_GAME_DIR does not resolve to an installed DST scripts.zip: ${archive}`);
    t.skip('Local integration requires installed DST; set DST_GAME_DIR to its Steam installation directory');
    return;
  }

  // Read the owning game installation without copying licensed game source into
  // this project. The Node ZIP reader needs no separate Python installation.
  const entries = unzipSync(readFileSync(archive), {
    filter: entry => entry.name === 'scripts/json.lua',
  });
  assert.ok(entries['scripts/json.lua'], `Missing scripts/json.lua in ${archive}`);
  const jsonSource = Buffer.from(entries['scripts/json.lua']).toString('utf8');

  const state = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(state);
  try {
    for (const [name, source] of [
      ['DST_JSON_SOURCE', jsonSource],
      ['DST_MOD_SOURCE', readFileSync(join(project, 'mod/modmain.lua'), 'utf8')],
    ]) {
      lua.lua_pushstring(state, to_luastring(source));
      lua.lua_setglobal(state, to_luastring(name));
    }

    const status = lauxlib.luaL_dostring(state,
      to_luastring(readFileSync(join(project, 'test/mod-sandbox.lua'), 'utf8')));
    assert.equal(status, lua.LUA_OK, status === lua.LUA_OK
      ? undefined
      : `Lua sandbox regression: ${to_jsstring(lua.lua_tolstring(state, -1))}`);

    lua.lua_getglobal(state, to_luastring('TEST_PAYLOADS'));
    const packets = [];
    const count = lua.lua_rawlen(state, -1);
    for (let index = 1; index <= count; index++) {
      lua.lua_rawgeti(state, -1, index);
      packets.push(JSON.parse(to_jsstring(lua.lua_tolstring(state, -1))));
      lua.lua_pop(state, 1);
    }

    assert.ok(packets.length >= 6, 'Expected frontend and in-world exchanges');
    assert.deepEqual(packets[0].results, []);
    assert.ok(packets.every(packet => Array.isArray(packet.results)));
    assert.ok(packets.every(packet => !packet.observation.observation_failed));
    assert.ok(packets.some(packet => packet.observation.player?.name === 'Wilson\'s "survivor"\n第二'));
    assert.ok(packets.some(packet => packet.results.some(result =>
      result.id === 'choose' && result.status === 'succeeded')));
  } finally {
    lua.lua_close(state);
  }
});
