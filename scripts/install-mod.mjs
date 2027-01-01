#!/usr/bin/env node
import { copyFile, lstat, mkdir, readFile, readdir, rename, rm, symlink, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { resolveGamePaths } from './paths.mjs';

const source = fileURLToPath(new URL('../mod/', import.meta.url));
const begin = '-- BEGIN DST MCP (managed by scripts/install-mod.mjs)';
const end = '-- END DST MCP';
const stanza = `${begin}\nForceEnableMod("dst_mcp")\n${end}`;

async function regularFile(path) {
  const info = await lstat(path);
  if (!info.isFile() || info.size === 0) throw new Error(`Expected a nonempty regular file: ${path}`);
  return readFile(path, 'utf8');
}

async function checkSource(path) {
  const info = await lstat(path);
  if (!info.isDirectory()) throw new Error(`Expected a mod source directory: ${path}`);
  for (const entry of await readdir(path, { withFileTypes: true })) {
    const child = join(path, entry.name);
    if (entry.isDirectory()) await checkSource(child);
    else if (entry.isFile()) await readFile(child);
    else throw new Error(`Mod source contains an unsupported file or symbolic link: ${child}`);
  }
}

async function installFiles(path, destination, platform) {
  for (const entry of await readdir(path, { withFileTypes: true })) {
    const sourceFile = join(path, entry.name);
    const destinationFile = join(destination, entry.name);
    if (entry.isDirectory()) {
      await mkdir(destinationFile);
      await installFiles(sourceFile, destinationFile, platform);
    } else if (platform === 'win32') {
      await copyFile(sourceFile, destinationFile);
    } else {
      await symlink(sourceFile, destinationFile);
    }
  }
}

export async function installMod({ contentsDir, platform = process.platform, sourceDir = source }) {
  if (!['darwin', 'win32'].includes(platform)) throw new Error('DST MCP installation supports macOS and Windows.');
  const contents = resolve(contentsDir);
  const mods = join(contents, 'mods');
  const destination = join(mods, 'dst_mcp');
  const settingsPath = join(mods, 'modsettings.lua');

  await checkSource(sourceDir);
  await regularFile(join(sourceDir, 'modinfo.lua'));
  await regularFile(join(sourceDir, 'modmain.lua'));
  await regularFile(join(sourceDir, 'modicon.xml'));
  const iconStat = await lstat(join(sourceDir, 'modicon.tex'));
  if (!iconStat.isFile() || iconStat.size < 18) {
    throw new Error(`Expected a nonempty compiled KTEX file: ${join(sourceDir, 'modicon.tex')}`);
  }
  await regularFile(join(sourceDir, 'scripts/dst_mcp/control.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/catalog_data.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/ruins_actions.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/ag_host.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/combat_host.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/native_rl_host.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/recorder.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/boss_router.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/ui_map_oracle.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/ui_combat_hud.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/combat_lua_runtime.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/combat_surface_weights.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/combat_caves_weights.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/ag_lua_runtime.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/ag_lua_weights.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/map_unet_client.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/map_unet_surface.lua'));
  await regularFile(join(sourceDir, 'scripts/dst_mcp/map_unet_caves.lua'));
  const scripts = await lstat(join(contents, 'data/databundles/scripts.zip'));
  if (!scripts.isFile()) throw new Error(`Not a DST game installation: ${contents}`);
  const settings = await regularFile(settingsPath);
  const starts = settings.split(begin).length - 1;
  const ends = settings.split(end).length - 1;
  if (starts !== ends || starts > 1 || (starts && settings.indexOf(begin) > settings.indexOf(end))) {
    throw new Error(`Malformed DST MCP marker block in ${settingsPath}; repair it before reinstalling.`);
  }
  const updatedSettings = starts
    ? settings.slice(0, settings.indexOf(begin)) + stanza + settings.slice(settings.indexOf(end) + end.length)
    : settings + (settings.endsWith('\n') ? '\n' : '\n\n') + stanza + '\n';

  try {
    const existing = await lstat(destination);
    if (!existing.isDirectory()) throw new Error(`Refusing to replace a non-directory or symbolic link: ${destination}`);
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }

  // Keep directories normal for DST enumeration. Windows copies need no symlink
  // privilege; macOS file links expose workspace edits after restarting the game.
  // Stage the complete mod before replacing only our previous installation.
  const staged = join(mods, `.dst_mcp-install-${process.pid}`);
  const stagedSettings = join(mods, `.dst_mcp-settings-${process.pid}.lua`);
  await mkdir(staged, { recursive: false });
  try {
    await installFiles(resolve(sourceDir), staged, platform);
    await writeFile(stagedSettings, updatedSettings, { flag: 'wx' });
    await rm(destination, { recursive: true, force: true });
    await rename(staged, destination);
    await rename(stagedSettings, settingsPath);
  } finally {
    await rm(staged, { recursive: true, force: true });
    await rm(stagedSettings, { force: true });
  }

  return { destination, settingsPath, platform };
}

async function main() {
  const args = process.argv.slice(2);
  if (args.length > 1 || args[0]?.startsWith('-')) {
    throw new Error('Usage: node scripts/install-mod.mjs [path-to-Dont-Starve-Together-installation]');
  }
  const { contentsDir } = resolveGamePaths({ gameDir: args[0] });
  const { destination, settingsPath, platform } = await installMod({ contentsDir });
  console.log(`${platform === 'win32' ? 'Copied' : 'Linked'} development mod: ${destination}`);
  console.log(`Enabled dst_mcp in: ${settingsPath}`);
  if (platform === 'win32') {
    console.log('After editing the mod, rerun npm run install:mod, then restart DST.');
  } else {
    console.log('Workspace edits apply after restarting DST. Keep this project at its current path.');
  }
  console.log('Accept the normal local-mod warning if shown.');
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(error => {
    console.error(`DST MCP install failed: ${error.message}`);
    process.exitCode = 1;
  });
}
