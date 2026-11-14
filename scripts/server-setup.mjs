#!/usr/bin/env node
import { constants } from 'node:fs';
import { copyFile, mkdir, open } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { localRoot, projectRoot } from './paths.mjs';

export async function setupServer({ storageRoot = process.env.DST_STORAGE_ROOT ?? localRoot } = {}) {
  const clusterPath = join(resolve(storageRoot), 'dst-dev', 'AgentDev');
  await mkdir(join(clusterPath, 'Master'), { recursive: true, mode: 0o700 });
  const createdFiles = [];
  for (const relativePath of ['cluster.ini', 'Master/server.ini']) {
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
  const { clusterPath, tokenPath, createdFiles } = await setupServer();
  console.log(`Development cluster: ${clusterPath}`);
  console.log(`Created ${createdFiles.length} missing files; existing configuration and saves preserved.`);
  console.log(`Put your Klei server token in ${tokenPath}; its contents stay local.`);
}
