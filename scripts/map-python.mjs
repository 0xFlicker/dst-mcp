#!/usr/bin/env node
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { posix, win32 } from 'node:path';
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
  const child = spawn(py, args, {
    cwd: projectRoot,
    stdio: 'inherit',
    env: { ...process.env, DST_MAP_LAUNCHER_PID: String(process.pid) },
  });
  const signals = process.platform === 'win32' ? ['SIGINT', 'SIGTERM'] : ['SIGINT', 'SIGTERM', 'SIGHUP'];
  const forward = sig => {
    if (child.exitCode === null && child.signalCode === null) {
      try { child.kill(sig); } catch {}
    }
  };
  const cleanup = () => {
    for (const sig of signals) process.off(sig, forward);
  };
  for (const sig of signals) process.on(sig, forward);
  child.once('error', err => {
    cleanup();
    console.error(`Failed to launch ${py}: ${err.message}`);
    process.exit(1);
  });
  child.once('exit', (code, signal) => {
    cleanup();
    if (signal) {
      process.kill(process.pid, signal);
      return;
    }
    process.exit(code ?? 1);
  });
}
