#!/usr/bin/env node
import { createInterface } from 'node:readline';
import { startGameServer } from './server-controller.mjs';
import { progressionOperation } from './server-progression.mjs';
import { runGuardianArrivalWatch } from './guardian-arrival.mjs';

const options = process.argv.slice(2);
if (options.length && (options.length !== 1 || options[0] !== '--guardian-arrival')) throw new Error('Usage: server-start.mjs [--guardian-arrival]');
const server = await startGameServer();
const guardianWatch = options.length ? runGuardianArrivalWatch(server).then(() => true, error => {
  console.error(`Guardian arrival watch failed: ${error.message}`);
  return false;
}) : null;
server.on('control_error', error => console.error(error.message));
const input = createInterface({ input: process.stdin, crlfDelay: Infinity });
let queue = Promise.resolve();
input.on('line', line => {
  if (!line.trim()) return;
  queue = queue.then(async () => {
    let request;
    try {
      request = JSON.parse(line);
      if (!['status', 'snapshots', 'checkpoint', 'rollback', 'shutdown'].includes(request.op)) throw new Error('Only typed status/snapshots/checkpoint/rollback/shutdown operations are accepted.');
      const result = await progressionOperation(server, request);
      console.log(JSON.stringify({ ...result, ok: true }));
    } catch (error) { console.error(JSON.stringify({ id: request?.id, ok: false, error: error.message })); }
  });
});
const stop = () => { server.shutdown().catch(error => { console.error(error.message); process.exitCode = 1; }); };
process.on('SIGINT', stop); process.on('SIGTERM', stop);
const result = await server.exit;
input.close();
process.exitCode = guardianWatch && !await guardianWatch ? 1 : result.code ?? 1;
