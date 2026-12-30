#!/usr/bin/env node
/**
 * Extract local DST Steam KTEX ground turf textures, mob/structure scrapbook icons,
 * character avatars, minimap icons, and inventory icons strictly into gitignored
 * `.local/textures/`. Never writes into tracked repository paths.
 */
import { existsSync, lstatSync } from 'node:fs';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { gameContents, localRoot, projectRoot } from './paths.mjs';

const args = process.argv.slice(2);
let dstDir = null;
const outDir = join(localRoot, 'textures');

for (let i = 0; i < args.length; i += 1) {
  if (args[i] === '--dst-dir') {
    if (!args[i + 1] || args[i + 1].startsWith('-')) {
      console.error(`Missing value for ${args[i]}`);
      process.exit(2);
    }
    dstDir = args[++i];
  } else if (args[i] === '--help' || args[i] === '-h') {
    console.log('Usage: node scripts/extract-viewer-assets.mjs [--dst-dir <DST data dir>]');
    process.exit(0);
  } else {
    console.error(`Unknown argument: ${args[i]}`);
    process.exit(2);
  }
}

if (!dstDir) {
  if (process.env.DST_DATA_DIR) {
    dstDir = process.env.DST_DATA_DIR;
  } else {
    dstDir = join(gameContents(), 'data');
  }
}

if (!existsSync(dstDir)) {
  console.error(`DST data directory not found at ${dstDir}. Install Don't Starve Together or pass --dst-dir.`);
  process.exit(1);
}

for (const dir of [localRoot, outDir]) {
  const stats = lstatSync(dir, { throwIfNoEntry: false });
  if (stats && (stats.isSymbolicLink() || !stats.isDirectory())) {
    console.error(`Expected a real directory at ${dir}`);
    process.exit(1);
  }
}

const exe = process.platform === 'win32' ? 'dst-viewer.exe' : 'dst-viewer';
const viewerBin = join(projectRoot, 'sim', 'dst-rust-sim', 'target', 'release', exe);
if (!existsSync(viewerBin)) {
  console.error(`dst-viewer release binary not found at ${viewerBin}. Build it first with:\n  cargo build --manifest-path sim/dst-rust-sim/Cargo.toml --release -p dst-viewer --offline`);
  process.exit(1);
}

const result = spawnSync(viewerBin, ['extract-assets', '--dst-dir', dstDir, '--out', outDir], {
  stdio: 'inherit',
});
if (result.error) {
  console.error(result.error.message);
  process.exit(1);
}
process.exit(result.status ?? 1);
