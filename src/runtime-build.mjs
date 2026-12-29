import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';

export const runtimeFiles = Object.freeze([
  'src/base-site.mjs', 'src/bridge.mjs', 'src/cave-forage.mjs', 'src/drop-route.mjs', 'src/expedition.mjs', 'src/incident.mjs', 'src/labyrinth.mjs', 'src/native-map.mjs', 'src/navigation.mjs', 'src/navigation-store.mjs', 'src/obs.mjs', 'src/oracle.mjs', 'src/orders.mjs', 'src/play.mjs', 'src/recipe-batch.mjs', 'src/runtime-build.mjs',
  'src/server.mjs', 'src/snapshots.mjs', 'src/station-policy.mjs', 'src/station-route.mjs', 'src/summary.mjs', 'src/survival.mjs', 'src/tasks.mjs', 'src/tools.mjs',
]);

// A startup snapshot, not a live disk fingerprint: edits require a restart.
export async function computeRuntimeBuild(root = new URL('../', import.meta.url)) {
  const sources = await Promise.all(runtimeFiles.map(file => readFile(new URL(file, root))));
  const hash = createHash('sha256');
  for (const [index, source] of sources.entries()) {
    hash.update(runtimeFiles[index]).update('\0').update(source).update('\0');
  }
  return Object.freeze({ sha256: hash.digest('hex'), files: runtimeFiles });
}
