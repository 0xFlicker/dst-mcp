import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { lstat, mkdir, mkdtemp, readFile, readdir, realpath, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { installMod } from '../scripts/install-mod.mjs';

const originalSettings = '-- Existing settings\r\nForceEnableMod("unrelated")\r\n';

async function fixture(t, platform) {
  const root = await mkdtemp(join(tmpdir(), 'dst-mcp-install-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const sourceDir = join(root, 'project source', 'mod');
  const gameDir = join(root, "Don't Starve Together");
  const contents = platform === 'darwin' ? join(gameDir, 'dontstarve_steam.app', 'Contents') : gameDir;
  const mods = join(contents, 'mods');
  const destination = join(mods, 'dst_mcp');
  const settingsPath = join(mods, 'modsettings.lua');
  for (const path of [join(sourceDir, 'scripts', 'dst_mcp'), join(contents, 'data', 'databundles'), join(destination, 'scripts', 'dst_mcp'), join(mods, 'unrelated')]) {
    await mkdir(path, { recursive: true });
  }
  await writeFile(join(sourceDir, 'modinfo.lua'), 'client_only_mod = true\n');
  await writeFile(join(sourceDir, 'modmain.lua'), 'print("initial")\n');
  await writeFile(join(sourceDir, 'modicon.xml'), '<Atlas><Texture filename="modicon.tex" /><Elements><Element name="modicon.tex" u1="0" u2="1" v1="0" v2="1" /></Elements></Atlas>\n');
  await writeFile(join(sourceDir, 'modicon.tex'), Buffer.concat([Buffer.from('KTEX', 'ascii'), Buffer.alloc(16)]));
  await writeFile(join(sourceDir, 'scripts', 'helper.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'control.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'catalog_data.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'ruins_actions.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'ag_host.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'combat_host.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'native_rl_host.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'recorder.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'boss_router.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'ui_map_oracle.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'ui_combat_hud.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'combat_lua_runtime.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'combat_surface_weights.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'combat_caves_weights.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'ag_lua_runtime.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'ag_lua_weights.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'map_unet_client.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'map_unet_surface.lua'), 'return {}\n');
  await writeFile(join(sourceDir, 'scripts', 'dst_mcp', 'map_unet_caves.lua'), 'return {}\n');
  await writeFile(join(contents, 'data', 'databundles', 'scripts.zip'), 'fixture');
  await writeFile(settingsPath, originalSettings);
  await writeFile(join(destination, 'obsolete.lua'), 'old mod file');
  await writeFile(join(destination, 'scripts', 'dst_mcp', 'combat.lua'), 'retired legacy combat.lua');
  await writeFile(join(mods, 'unrelated', 'keep.txt'), 'unrelated content');
  return { root, sourceDir, gameDir, contentsDir: contents, mods, destination, settingsPath, platform };
}

for (const platform of ['win32', 'darwin']) {
  test(`${platform}: installs, syncs, and preserves unrelated files`, {
    skip: platform === 'darwin' && process.platform === 'win32' ? 'macOS links require symlink privileges on Windows' : false,
  }, async t => {
    const f = await fixture(t, platform);
    await installMod(f);
    assert.ok((await lstat(f.destination)).isDirectory());
    assert.ok((await lstat(join(f.destination, 'scripts'))).isDirectory());
    for (const relative of [
      'modmain.lua',
      'modinfo.lua',
      'modicon.xml',
      'modicon.tex',
      join('scripts', 'helper.lua'),
      join('scripts', 'dst_mcp', 'control.lua'),
      join('scripts', 'dst_mcp', 'catalog_data.lua'),
      join('scripts', 'dst_mcp', 'ruins_actions.lua'),
      join('scripts', 'dst_mcp', 'ag_host.lua'),
      join('scripts', 'dst_mcp', 'combat_host.lua'),
      join('scripts', 'dst_mcp', 'native_rl_host.lua'),
      join('scripts', 'dst_mcp', 'recorder.lua'),
      join('scripts', 'dst_mcp', 'boss_router.lua'),
      join('scripts', 'dst_mcp', 'ui_map_oracle.lua'),
      join('scripts', 'dst_mcp', 'ui_combat_hud.lua'),
      join('scripts', 'dst_mcp', 'combat_lua_runtime.lua'),
      join('scripts', 'dst_mcp', 'combat_surface_weights.lua'),
      join('scripts', 'dst_mcp', 'combat_caves_weights.lua'),
      join('scripts', 'dst_mcp', 'ag_lua_runtime.lua'),
      join('scripts', 'dst_mcp', 'ag_lua_weights.lua'),
      join('scripts', 'dst_mcp', 'map_unet_client.lua'),
      join('scripts', 'dst_mcp', 'map_unet_surface.lua'),
      join('scripts', 'dst_mcp', 'map_unet_caves.lua'),
    ]) {
      const installed = join(f.destination, relative);
      const info = await lstat(installed);
      assert.equal(info.isSymbolicLink(), platform === 'darwin');
      assert.equal(info.isFile(), platform === 'win32');
      if (platform === 'darwin') assert.equal(await realpath(installed), await realpath(join(f.sourceDir, relative)));
      assert.equal(await readFile(installed, 'utf8'), await readFile(join(f.sourceDir, relative), 'utf8'));
    }
    await assert.rejects(lstat(join(f.destination, 'scripts', 'dst_mcp', 'combat.lua')), { code: 'ENOENT' });
    assert.deepEqual((await readdir(f.destination)).sort(), ['modicon.tex', 'modicon.xml', 'modinfo.lua', 'modmain.lua', 'scripts']);
    const settings = await readFile(f.settingsPath, 'utf8');
    assert.ok(settings.startsWith(originalSettings));
    assert.equal(settings.split('ForceEnableMod("dst_mcp")').length, 2);
    assert.equal(await readFile(join(f.mods, 'unrelated', 'keep.txt'), 'utf8'), 'unrelated content');

    await writeFile(join(f.sourceDir, 'modmain.lua'), 'print("updated")\n');
    assert.equal(await readFile(join(f.destination, 'modmain.lua'), 'utf8'), platform === 'darwin' ? 'print("updated")\n' : 'print("initial")\n');
    await writeFile(join(f.destination, 'stale.lua'), 'remove on next install');
    await installMod(f);
    assert.equal(await readFile(join(f.destination, 'modmain.lua'), 'utf8'), 'print("updated")\n');
    await assert.rejects(lstat(join(f.destination, 'stale.lua')), { code: 'ENOENT' });
    assert.equal(await readFile(f.settingsPath, 'utf8'), settings);
    assert.equal(await readFile(join(f.mods, 'unrelated', 'keep.txt'), 'utf8'), 'unrelated content');
  });
}

test('incomplete source fails before changing the installation', async t => {
  const f = await fixture(t, 'win32');
  await rm(join(f.sourceDir, 'modmain.lua'));
  await assert.rejects(installMod(f), /modmain\.lua/);
  assert.equal(await readFile(join(f.destination, 'obsolete.lua'), 'utf8'), 'old mod file');
  assert.equal(await readFile(f.settingsPath, 'utf8'), originalSettings);
});

test('malformed managed settings fail before changing mod files', async t => {
  const f = await fixture(t, 'win32');
  const malformed = originalSettings + '-- BEGIN DST MCP (managed by scripts/install-mod.mjs)\n';
  await writeFile(f.settingsPath, malformed);
  await assert.rejects(installMod(f), /Malformed DST MCP marker/);
  assert.equal(await readFile(join(f.destination, 'obsolete.lua'), 'utf8'), 'old mod file');
  assert.equal(await readFile(f.settingsPath, 'utf8'), malformed);
});

test('a non-directory destination is not overwritten', async t => {
  const f = await fixture(t, 'win32');
  await rm(f.destination, { recursive: true });
  await writeFile(f.destination, 'keep this file');
  await assert.rejects(installMod(f), /Refusing to replace/);
  assert.equal(await readFile(f.destination, 'utf8'), 'keep this file');
  assert.equal(await readFile(f.settingsPath, 'utf8'), originalSettings);
});

test('a destination symlink is rejected without following it', {
  skip: process.platform === 'win32' ? 'Does not require Windows symlink privileges' : false,
}, async t => {
  const f = await fixture(t, 'darwin');
  await rm(f.destination, { recursive: true });
  await symlink(join(f.mods, 'unrelated'), f.destination);
  await assert.rejects(installMod(f), /Refusing to replace/);
  assert.ok((await lstat(f.destination)).isSymbolicLink());
  assert.equal(await readFile(join(f.mods, 'unrelated', 'keep.txt'), 'utf8'), 'unrelated content');
  assert.equal(await readFile(f.settingsPath, 'utf8'), originalSettings);
});

test('CLI works from another working directory with a spaced game path', {
  skip: !['darwin', 'win32'].includes(process.platform) ? 'CLI targets macOS and Windows' : false,
}, async t => {
  const f = await fixture(t, process.platform);
  const script = fileURLToPath(new URL('../scripts/install-mod.mjs', import.meta.url));
  const child = spawnSync(process.execPath, [script, f.gameDir], { cwd: f.root, encoding: 'utf8' });
  assert.equal(child.status, 0, child.stderr);
  assert.match(child.stdout, /Enabled dst_mcp/);
  assert.equal(await readFile(f.settingsPath, 'utf8'), originalSettings + '\n-- BEGIN DST MCP (managed by scripts/install-mod.mjs)\nForceEnableMod("dst_mcp")\n-- END DST MCP\n');
});
