#!/usr/bin/env node
import { spawn } from 'node:child_process';
import { createWriteStream } from 'node:fs';
import { access, mkdir, stat } from 'node:fs/promises';
import { constants } from 'node:fs';
import { join, resolve } from 'node:path';
import { localRoot, resolveGamePaths } from './paths.mjs';

// Keep development saves outside Steam and separate from the user's game saves.
const storageRoot = resolve(process.env.DST_STORAGE_ROOT ?? localRoot);
const configurationDirectory = 'dst-dev';
const clusterName = 'AgentDev';
const clusterPath = join(storageRoot, configurationDirectory, clusterName);
const { serverExecutable: executable, serverCwd } = resolveGamePaths();
const tokenPath = join(clusterPath, 'cluster_token.txt');

await access(executable, constants.X_OK).catch((error) => {
  throw new Error(`Cannot run the DST server at ${executable}. Install DST in Steam or set DST_GAME_DIR to its game installation directory.`, { cause: error });
});
const token = await stat(tokenPath).catch((error) => {
  if (error.code === 'ENOENT') return null;
  throw error;
});
if (!token?.isFile() || token.size === 0) {
  throw new Error(`Run the server setup, then put a Klei cluster token in ${tokenPath}. The token file must be nonempty.`);
}
for (const configPath of [join(clusterPath, 'cluster.ini'), join(clusterPath, 'Master/server.ini')]) {
  await access(configPath).catch((error) => {
    throw new Error(`Cannot read ${configPath}. Run the server setup to create missing configuration.`, { cause: error });
  });
}
await mkdir(join(clusterPath, 'Master'), { recursive: true });

const outputPath = join(clusterPath, 'Master/launcher.log');
const output = createWriteStream(outputPath, { flags: 'a', mode: 0o600 });
let child;
try {
  child = spawn(executable, [
    '-persistent_storage_root', storageRoot,
    '-conf_dir', configurationDirectory,
    '-cluster', clusterName,
    '-shard', 'Master',
    '-bind_ip', '127.0.0.1',
    '-port', '10999',
    '-console',
    '-monitor_parent_process', String(process.pid),
  ], {
    cwd: serverCwd,
    stdio: ['pipe', 'pipe', 'pipe'],
  });
} catch (error) {
  output.end();
  if (error.errno === -86) {
    console.error('DST is an Intel application. Install Rosetta using the macOS prompt when opening DST, then run this launcher again.');
  } else {
    console.error(`Could not launch DST server: ${error.message}`);
  }
  process.exit(1);
}

let announced = false;
let networkStarted = false;
let worldLoaded = false;
let tail = '';
const readiness = setTimeout(() => {
  console.error(`Server has not reported readiness within 90 seconds. Check ${outputPath}.`);
}, 90_000);
readiness.unref();

function capture(chunk) {
  // Game diagnostics remain in local files; stdout does not relay account data.
  output.write(chunk);
  tail = (tail + chunk.toString('utf8')).slice(-4096);
  networkStarted ||= /Online Server Started on port: 10999/.test(tail);
  worldLoaded ||= /Telling Client our new session identifier:/.test(tail);
  if (!announced && networkStarted && worldLoaded) {
    announced = true;
    clearTimeout(readiness);
    console.log(`DST server ready; pid=${child.pid}; address=127.0.0.1:10999; log=${outputPath}`);
  }
}
child.stdout.on('data', capture);
child.stderr.on('data', capture);
child.once('spawn', () => console.log(`Starting DST server; pid=${child.pid}; log=${outputPath}`));
child.once('error', (error) => {
  clearTimeout(readiness);
  output.end();
  console.error(`Could not launch DST server: ${error.message}`);
  process.exitCode = 1;
});
child.once('exit', (code, signal) => {
  clearTimeout(readiness);
  output.end();
  console.log(`DST server exited; code=${code ?? 'none'}; signal=${signal ?? 'none'}`);
  process.exitCode = code ?? (signal ? 1 : 0);
});

let stopping = false;
function stop() {
  if (stopping) return;
  stopping = true;
  console.log('Saving and stopping DST server.');
  child.stdin.write('c_shutdown(true)\n');
  const forceStop = setTimeout(() => child.kill('SIGTERM'), 15_000);
  forceStop.unref();
}
process.on('SIGINT', stop);
process.on('SIGTERM', stop);
