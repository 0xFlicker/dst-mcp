import test from 'node:test';
import assert from 'node:assert/strict';
import { homedir } from 'node:os';
import { join, posix } from 'node:path';
import { gameContents, localRoot, projectRoot, resolveGamePaths } from '../scripts/paths.mjs';

function setEnvironment(t, name, value) {
  const previous = process.env[name];
  if (value === undefined) delete process.env[name];
  else process.env[name] = value;
  t.after(() => {
    if (previous === undefined) delete process.env[name];
    else process.env[name] = previous;
  });
}

test('macOS resolves game resources and the validated bundled server directory', () => {
  const paths = resolveGamePaths({ gameDir: '/Volumes/Games/SteamLibrary/steamapps/common/Don\'t Starve Together', platform: 'darwin' });
  assert.equal(paths.contentsDir, "/Volumes/Games/SteamLibrary/steamapps/common/Don't Starve Together/dontstarve_steam.app/Contents");
  assert.equal(paths.modsDir, `${paths.contentsDir}/mods`);
  assert.equal(paths.serverCwd, `${paths.contentsDir}/MacOS`);
  assert.equal(paths.serverExecutable, `${paths.serverCwd}/dontstarve_dedicated_server_nullrenderer`);
});

test('Windows resolves a nondefault Steam library with native path separators', () => {
  const paths = resolveGamePaths({ gameDir: "D:\\SteamLibrary\\steamapps\\common\\Don't Starve Together", platform: 'win32' });
  assert.equal(paths.contentsDir, "D:\\SteamLibrary\\steamapps\\common\\Don't Starve Together");
  assert.equal(paths.modsDir, `${paths.contentsDir}\\mods`);
  assert.equal(paths.serverCwd, `${paths.contentsDir}\\bin64`);
  assert.equal(paths.serverExecutable, `${paths.serverCwd}\\dontstarve_dedicated_server_nullrenderer_x64.exe`);
});

test('game directory option overrides the canonical environment variable', (t) => {
  setEnvironment(t, 'DST_GAME_DIR', '/Volumes/Environment/DST');
  assert.equal(gameContents({ platform: 'darwin' }), '/Volumes/Environment/DST/dontstarve_steam.app/Contents');
  assert.equal(gameContents({ gameDir: '/Volumes/Explicit/DST', platform: 'darwin' }), '/Volumes/Explicit/DST/dontstarve_steam.app/Contents');
});

test('standard Steam paths and local runtime directory do not depend on checkout depth', (t) => {
  setEnvironment(t, 'DST_GAME_DIR', undefined);
  setEnvironment(t, 'ProgramFiles(x86)', 'C:\\Program Files (x86)');
  assert.equal(resolveGamePaths({ platform: 'darwin' }).gameDir, posix.resolve(homedir(), "Library/Application Support/Steam/steamapps/common/Don't Starve Together"));
  assert.equal(resolveGamePaths({ platform: 'win32' }).gameDir, "C:\\Program Files (x86)\\Steam\\steamapps\\common\\Don't Starve Together");
  assert.equal(localRoot, join(projectRoot, '.local'));
});

test('unsupported platforms fail explicitly', () => {
  assert.throws(() => resolveGamePaths({ platform: 'linux' }), /Unsupported platform: linux/);
});
