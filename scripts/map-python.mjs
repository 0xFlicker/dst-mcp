#!/usr/bin/env node
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join, posix, win32 } from 'node:path';
import { pathToFileURL } from 'node:url';
import { projectRoot } from './paths.mjs';

export function resolveMapPython({
  root = projectRoot,
  platform = process.platform,
  env = process.env,
  exists = existsSync,
} = {}) {
  const override = typeof env?.DST_MAP_PYTHON === 'string' ? env.DST_MAP_PYTHON.trim() : '';
  if (override) return override;
  const p = platform === 'win32' ? win32 : posix;
  const venvPy = platform === 'win32'
    ? p.join(root, '.local', 'venv', 'Scripts', 'python.exe')
    : p.join(root, '.local', 'venv', 'bin', 'python');
  if (exists(venvPy)) return venvPy;
  return platform === 'win32' ? 'python' : 'python3';
}

const isMain = process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url;
if (isMain) {
  const args = process.argv.slice(2);
  if (!args.length) {
    console.error('Usage: node scripts/map-python.mjs <python args...>');
    process.exit(2);
  }
  const py = resolveMapPython();
  const res = spawnSync(py, args, { cwd: projectRoot, stdio: 'inherit' });
  if (res.error) {
    console.error(`Failed to launch ${py}: ${res.error.message}`);
    process.exit(1);
  }
  if (res.signal) {
    process.kill(process.pid, res.signal);
  }
  process.exit(res.status ?? 1);
}
