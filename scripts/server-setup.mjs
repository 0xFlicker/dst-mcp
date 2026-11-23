#!/usr/bin/env node
import { constants } from 'node:fs';
import { copyFile, mkdir, open, readFile, readdir, writeFile } from 'node:fs/promises';
import { randomBytes } from 'node:crypto';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { localRoot, projectRoot } from './paths.mjs';

export async function setupServer({ storageRoot = process.env.DST_STORAGE_ROOT ?? localRoot, caves = false } = {}) {
  const clusterPath = join(resolve(storageRoot), 'dst-dev', 'AgentDev');
  await mkdir(clusterPath, { recursive: true, mode: 0o700 });
  const paths = ['Master/server.ini'];
  const createdFiles = [];
  if (caves) {
    const entries = await readdir(clusterPath);
    if (!entries.length) {
      const template = await readFile(join(projectRoot, 'config/cluster.ini'), 'utf8');
      const config = template.replace('shard_enabled = false', [
        'shard_enabled = true', 'bind_ip = 127.0.0.1', 'master_ip = 127.0.0.1',
        'master_port = 10888', `cluster_key = ${randomBytes(24).toString('hex')}`,
      ].join('\n'));
      await writeFile(join(clusterPath, 'cluster.ini'), config, { flag: 'wx', mode: 0o600 });
      createdFiles.push('cluster.ini');
    } else {
      const config = entries.includes('cluster.ini') && await readFile(join(clusterPath, 'cluster.ini'), 'utf8');
      if (!config || !/^\s*shard_enabled\s*=\s*true\s*$/mi.test(config)) throw new Error('Caves require a fresh storage root or an existing cave cluster. Existing worlds are preserved.');
    }
    await mkdir(join(clusterPath, 'Caves'), { recursive: true, mode: 0o700 });
    paths.push('Caves/server.ini', 'Caves/worldgenoverride.lua');
  } else paths.unshift('cluster.ini');
  await mkdir(join(clusterPath, 'Master'), { recursive: true, mode: 0o700 });
  for (const relativePath of paths) {
    try {
      await copyFile(join(projectRoot, 'config', relativePath), join(clusterPath, relativePath), constants.COPYFILE_EXCL);
      createdFiles.push(relativePath);
    } catch (error) {
      if (error.code !== 'EEXIST') throw error;
    }
  }
  const tokenPath = join(clusterPath, 'cluster_token.txt');
  try {
    const tokenFile = await open(tokenPath, 'wx', 0o600);
    await tokenFile.close();
    createdFiles.push('cluster_token.txt');
  } catch (error) {
    if (error.code !== 'EEXIST') throw error;
  }
  return { clusterPath, tokenPath, createdFiles };
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  const args = process.argv.slice(2);
  if (args.some(arg => arg !== '--caves')) throw new Error('Usage: server-setup.mjs [--caves]');
  const { clusterPath, tokenPath, createdFiles } = await setupServer({ caves: args.includes('--caves') });
  console.log(`Development cluster: ${clusterPath}`);
  console.log(`Created ${createdFiles.length} missing files; existing configuration and saves preserved.`);
  console.log(`Put your Klei server token in ${tokenPath}; its contents stay local.`);
}
