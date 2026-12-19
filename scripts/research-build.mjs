// Fingerprint a local installation without exporting its files, paths or account.
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { readdir, readFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { computeRuntimeBuild } from '../src/runtime-build.mjs';
import { projectRoot, resolveGamePaths } from './paths.mjs';

async function digest(path) {
  const hash = createHash('sha256');
  for await (const bytes of createReadStream(path)) hash.update(bytes);
  return hash.digest('hex');
}

async function sources(root, files) {
  const hash = createHash('sha256');
  for (const name of files) hash.update(name).update('\0').update(await digest(join(root, name))).update('\0');
  return hash.digest('hex');
}

export async function researchBuild(paths = resolveGamePaths()) {
  const client = process.platform === 'win32' ? 'dontstarve_steam_x64.exe' : 'dontstarve_steam';
  const installed = join(paths.modsDir, 'dst_mcp');
  const lua = async dir => (await readdir(dir, { recursive: true }))
    .filter(name => name.endsWith('.lua')).map(name => name.replaceAll('\\', '/')).sort();
  const files = await lua(installed);
  const adapter = await sources(installed, files);
  const local = join(projectRoot, 'mod');
  if (adapter !== await sources(local, await lua(local))) throw new Error('Installed client Lua differs from this checkout.');
  const version = (await readFile(join(installed, 'modinfo.lua'), 'utf8')).match(/^version\s*=\s*"([^"]+)"/m)?.[1];
  if (!version) throw new Error('Cannot verify installed adapter version.');
  // Hash the producer and MCP tool definitions, including behavior changes
  // that could alter the meaning of a field without changing its name.
  return {
    client: await digest(join(paths.serverCwd, client)),
    dedicated: await digest(paths.serverExecutable),
    game_scripts: await digest(join(paths.contentsDir, 'data/databundles/scripts.zip')),
    adapter_version: version,
    adapter,
    observation_actions: await sources(projectRoot, [...files.map(name => 'mod/' + name), 'src/tools.mjs']),
    bridge: (await computeRuntimeBuild()).sha256,
  };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  console.log(JSON.stringify(await researchBuild(), null, 2));
}
