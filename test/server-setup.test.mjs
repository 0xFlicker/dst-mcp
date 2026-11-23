import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setupServer } from '../scripts/server-setup.mjs';

async function temporaryStorage(t) {
  const storageRoot = await mkdtemp(join(tmpdir(), 'dst-mcp-setup-'));
  t.after(() => rm(storageRoot, { recursive: true, force: true }));
  return storageRoot;
}

test('setup creates one surface cluster and an empty private token file', async (t) => {
  const storageRoot = await temporaryStorage(t);
  const result = await setupServer({ storageRoot });
  assert.equal(result.clusterPath, join(storageRoot, 'dst-dev', 'AgentDev'));
  assert.deepEqual(result.createdFiles, ['cluster.ini', 'Master/server.ini', 'cluster_token.txt']);
  const config = await readFile(join(result.clusterPath, 'cluster.ini'), 'utf8');
  assert.match(config, /offline_cluster = false/);
  assert.match(config, /lan_only_cluster = true/);
  assert.match(config, /shard_enabled = false/);
  assert.match(await readFile(join(result.clusterPath, 'Master/server.ini'), 'utf8'), /server_port = 10999/);
  const token = await stat(result.tokenPath);
  assert.equal(token.size, 0);
  if (process.platform !== 'win32') assert.equal(token.mode & 0o777, 0o600);
});

test('setup preserves existing configuration, token, and world saves', async (t) => {
  const storageRoot = await temporaryStorage(t);
  const original = await setupServer({ storageRoot });
  const configPath = join(original.clusterPath, 'cluster.ini');
  const savedWorld = join(original.clusterPath, 'Master/save/world');
  await writeFile(configPath, 'custom existing configuration');
  await writeFile(original.tokenPath, 'synthetic-test-token');
  await mkdir(join(original.clusterPath, 'Master/save'));
  await writeFile(savedWorld, 'existing world');
  const repeated = await setupServer({ storageRoot });
  assert.deepEqual(repeated.createdFiles, []);
  assert.equal(await readFile(configPath, 'utf8'), 'custom existing configuration');
  assert.equal(await readFile(original.tokenPath, 'utf8'), 'synthetic-test-token');
  assert.equal(await readFile(savedWorld, 'utf8'), 'existing world');
});

test('setup reports filesystem failures instead of treating them as existing files', async (t) => {
  const storageRoot = await temporaryStorage(t);
  await writeFile(join(storageRoot, 'dst-dev'), 'blocks the required directory');
  await assert.rejects(setupServer({ storageRoot }), /ENOTDIR|EEXIST/);
});

test('fresh cave setup binds both shards locally, selects the cave preset, and preserves its private key', async t => {
  const storageRoot = await temporaryStorage(t);
  const { clusterPath, tokenPath } = await setupServer({ storageRoot, caves: true });
  const config = await readFile(join(clusterPath, 'cluster.ini'), 'utf8');
  assert.match(config, /shard_enabled = true/);
  assert.match(config, /bind_ip = 127\.0\.0\.1/);
  assert.match(config, /master_ip = 127\.0\.0\.1/);
  assert.match(config, /cluster_key = [0-9a-f]{48}/);
  assert.match(await readFile(join(clusterPath, 'Caves/server.ini'), 'utf8'), /server_port = 11000/);
  assert.match(await readFile(join(clusterPath, 'Caves/worldgenoverride.lua'), 'utf8'), /preset = "DST_CAVE"/);
  await writeFile(tokenPath, 'fixture-token');
  assert.deepEqual((await setupServer({ storageRoot, caves: true })).createdFiles, []);
  assert.equal(await readFile(join(clusterPath, 'cluster.ini'), 'utf8'), config);
  assert.equal(await readFile(tokenPath, 'utf8'), 'fixture-token');
});

test('requesting cave setup on a surface save refuses to create a Caves directory', async t => {
  const storageRoot = await temporaryStorage(t);
  const { clusterPath } = await setupServer({ storageRoot });
  await assert.rejects(setupServer({ storageRoot, caves: true }), /fresh storage root/);
  await assert.rejects(stat(join(clusterPath, 'Caves')), { code: 'ENOENT' });
});
