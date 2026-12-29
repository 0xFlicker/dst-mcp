#!/usr/bin/env node
/**
 * Build standalone Steam Workshop release bundle for `Constant Mind — Neural Map & Combat`.
 *
 * Implements Option B (single codebase, build-time MCP exclusion):
 *  - Strips all `-- [[MCP_BRIDGE_BEGIN]]` .. `-- [[MCP_BRIDGE_END]]` blocks from `mod/modmain.lua`
 *    and sets `local MCP_BRIDGE_INCLUDED = false`.
 *  - Prepends clear open-source transparency headers to all 8 pure-Lua neural runtime & weight files.
 *  - Copies approved Workshop preview (`512x512`, <1 MB) and optional compiled `modicon.{tex,xml}`.
 *  - Fails fast if ANY forbidden network/MCP/localhost/port/jargon token appears in the output.
 */
import { copyFile, lstat, mkdir, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { zipSync } from 'fflate';
import { parseKtexHeader } from './build-modicon.mjs';

const defaultRoot = fileURLToPath(new URL('../', import.meta.url));
const defaultOut = join(defaultRoot, '.local', 'workshop', 'constant_mind');

const BEGIN_MARK = '-- [[MCP_BRIDGE_BEGIN]]';
const END_MARK = '-- [[MCP_BRIDGE_END]]';

const CORE_SCRIPTS = [
  'control.lua',
  'catalog_data.lua',
  'ruins_actions.lua',
  'ag_host.lua',
  'combat_host.lua',
  'cooking.lua',
  'boss_router.lua',
  'ui_map_oracle.lua',
  'ui_combat_hud.lua',
];

const MODEL_SCRIPTS = [
  { file: 'combat_lua_runtime.lua', role: 'General Combat Neural Runtime (pure Lua 5.1.4)' },
  { file: 'combat_surface_weights.lua', role: 'Surface Combat Quantized int8 Numeric Weights' },
  { file: 'combat_caves_weights.lua', role: 'Caves Combat Quantized int8 Numeric Weights' },
  { file: 'ag_lua_runtime.lua', role: 'Miniboss Specialist Neural Runtime (pure Lua 5.1.4)' },
  { file: 'ag_lua_weights.lua', role: 'Miniboss Specialist Quantized int8 Numeric Weights' },
  { file: 'map_unet_client.lua', role: 'Map Oracle Coroutine-Sliced Runtime (pure Lua 5.1.4)' },
  { file: 'map_unet_surface.lua', role: 'Surface Map Oracle Quantized int8 Numeric Weights' },
  { file: 'map_unet_caves.lua', role: 'Caves Map Oracle Quantized int8 Numeric Weights' },
];

const WEIGHT_FILES = new Set([
  'combat_surface_weights.lua',
  'combat_caves_weights.lua',
  'ag_lua_weights.lua',
  'map_unet_surface.lua',
  'map_unet_caves.lua',
]);

const PLAYER_FACING_FILES = new Set([
  'modinfo.lua',
  'scripts/dst_mcp/boss_router.lua',
  'scripts/dst_mcp/ui_map_oracle.lua',
  'scripts/dst_mcp/ui_combat_hud.lua',
]);

export function stripMcpBridge(source) {
  let out = source.replace(/local\s+MCP_BRIDGE_INCLUDED\s*=\s*true\b/, 'local MCP_BRIDGE_INCLUDED = false');
  if (out === source) {
    throw new Error('Could not locate `local MCP_BRIDGE_INCLUDED = true` flag in mod/modmain.lua');
  }
  const lines = out.split(/\r?\n/);
  const kept = [];
  let inBlock = false;
  let strippedBlocks = 0;
  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (trimmed === BEGIN_MARK) {
      if (inBlock) throw new Error(`Nested ${BEGIN_MARK} at line ${i + 1}`);
      inBlock = true;
      strippedBlocks += 1;
      continue;
    }
    if (trimmed === END_MARK) {
      if (!inBlock) throw new Error(`Unmatched ${END_MARK} at line ${i + 1}`);
      inBlock = false;
      continue;
    }
    if (!inBlock) kept.push(lines[i]);
  }
  if (inBlock) throw new Error(`Unclosed ${BEGIN_MARK} block at end of mod/modmain.lua`);
  if (strippedBlocks === 0) throw new Error('Expected at least one MCP_BRIDGE block to strip');
  return { code: kept.join('\n') + '\n', strippedBlocks };
}

function transparencyHeader(role, source) {
  const shaMatch = source.match(/weights_sha256\s*=\s*"([0-9a-fA-F]{16,64})"/);
  const shaLine = shaMatch ? `-- weights_sha256: ${shaMatch[1]}\n` : '';
  return (
    `-- ===========================================================================\n` +
    `-- Constant Mind — ${role}\n` +
    `-- Open-source pure-Lua 5.1.4 neural inference / quantized int8 numeric weights.\n` +
    shaLine +
    `-- No obfuscation, no network calls, no external binaries; 100% client-local.\n` +
    `-- ===========================================================================\n`
  );
}

async function listFilesRecursive(dir) {
  const result = [];
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      result.push(...await listFilesRecursive(full));
    } else if (entry.isFile()) {
      result.push(full);
    }
  }
  return result;
}

export async function auditWorkshopBundle(outDir) {
  const files = await listFilesRecursive(outDir);
  const violations = [];
  const globalForbidden = [
    /QueryServer/i,
    /127\.0\.0\.1/,
    /\blocalhost\b/i,
    /http:\/\//i,
    /\bdemo_endpoint\b/,
    /armor\.watchdog/,
    /\bupdate_gifts\b/,
    /waiting for bridge/i,
    /MCP_BRIDGE_BEGIN|MCP_BRIDGE_END/,
  ];
  const nonWeightPortForbidden = [/8766/, /8767/, /8768/, /8769/];
  const weightPortForbidden = [/(?<![0-9.])876[6789](?![0-9])/];
  const jargonForbidden = [/\b(15|10)\s*hz\b/i, /\bancient\s+guardian\b/i];

  let totalBytes = 0;
  const zipInput = {};

  for (const abs of files) {
    const rel = relative(outDir, abs).replace(/\\/g, '/');
    const buf = await readFile(abs);
    totalBytes += buf.length;
    zipInput[rel] = new Uint8Array(buf);

    if (rel === 'preview.jpg') {
      if (buf.length === 0 || buf.length >= 1_000_000) {
        violations.push(`preview.jpg must be >0 and <1,000,000 bytes (got ${buf.length})`);
      }
      continue;
    }
    if (rel === 'modicon.tex') {
      try {
        const hdr = parseKtexHeader(buf);
        if (hdr.mips[0].width !== 256 || hdr.mips[0].height !== 256) {
          violations.push(`modicon.tex must be 256x256 (got ${hdr.mips[0].width}x${hdr.mips[0].height})`);
        }
      } catch (err) {
        violations.push(`modicon.tex invalid KTEX: ${err.message}`);
      }
      continue;
    }
    if (!rel.endsWith('.lua') && !rel.endsWith('.xml')) continue;
    const text = buf.toString('utf8');
    const base = rel.split('/').pop();

    for (const pat of globalForbidden) {
      if (pat.test(text)) violations.push(`${rel}: matched forbidden pattern ${pat}`);
    }
    if (WEIGHT_FILES.has(base)) {
      for (const pat of weightPortForbidden) {
        if (pat.test(text)) violations.push(`${rel}: matched standalone port token ${pat}`);
      }
    } else {
      for (const pat of nonWeightPortForbidden) {
        if (pat.test(text)) violations.push(`${rel}: matched forbidden port pattern ${pat}`);
      }
    }
    if (PLAYER_FACING_FILES.has(rel)) {
      for (const pat of jargonForbidden) {
        if (pat.test(text)) violations.push(`${rel}: matched forbidden player-facing jargon ${pat}`);
      }
    }
  }

  if (violations.length > 0) {
    throw new Error(`Workshop bundle audit failed (${violations.length} violation(s)):\n  - ${violations.join('\n  - ')}`);
  }

  const zipped = zipSync(zipInput, { level: 6 });
  return {
    fileCount: files.length,
    uncompressedBytes: totalBytes,
    zippedBytes: zipped.length,
    files: Object.keys(zipInput).sort(),
  };
}

export async function buildWorkshop({ rootDir = defaultRoot, outDir = defaultOut } = {}) {
  const root = resolve(rootDir);
  const out = resolve(outDir);
  const modDir = join(root, 'mod');
  const modScriptsDir = join(modDir, 'scripts', 'dst_mcp');
  const assetsDir = join(root, 'assets', 'workshop');

  await rm(out, { recursive: true, force: true });
  await mkdir(join(out, 'scripts', 'dst_mcp'), { recursive: true });

  // 1. Strip MCP bridge blocks from modmain.lua.
  const rawModmain = await readFile(join(modDir, 'modmain.lua'), 'utf8');
  const { code: cleanModmain, strippedBlocks } = stripMcpBridge(rawModmain);
  await writeFile(join(out, 'modmain.lua'), cleanModmain, 'utf8');

  // 2. Copy modinfo.lua and compiled modicon.{tex,xml} (prefer mod/, fallback assets/workshop/).
  let modinfo = await readFile(join(modDir, 'modinfo.lua'), 'utf8');
  const modiconTex = existsSync(join(modDir, 'modicon.tex'))
    ? join(modDir, 'modicon.tex')
    : join(assetsDir, 'modicon.tex');
  const modiconXml = existsSync(join(modDir, 'modicon.xml'))
    ? join(modDir, 'modicon.xml')
    : join(assetsDir, 'modicon.xml');
  const hasCompiledIcon = existsSync(modiconTex) && existsSync(modiconXml);
  if (hasCompiledIcon) {
    if (!/\bicon_atlas\s*=/.test(modinfo)) {
      modinfo = modinfo.trimEnd() + '\n\nicon_atlas = "modicon.xml"\nicon = "modicon.tex"\n';
    }
    await copyFile(modiconTex, join(out, 'modicon.tex'));
    await copyFile(modiconXml, join(out, 'modicon.xml'));
  }
  await writeFile(join(out, 'modinfo.lua'), modinfo, 'utf8');

  // 3. Copy Workshop preview image (<1 MB).
  const previewSrc = join(assetsDir, 'preview.jpg');
  const previewStat = await lstat(previewSrc);
  if (!previewStat.isFile() || previewStat.size === 0 || previewStat.size >= 1_000_000) {
    throw new Error(`Invalid Workshop preview image: ${previewSrc} (${previewStat.size} bytes)`);
  }
  await copyFile(previewSrc, join(out, 'preview.jpg'));

  // 4. Copy core standalone client modules.
  for (const file of CORE_SCRIPTS) {
    await copyFile(join(modScriptsDir, file), join(out, 'scripts', 'dst_mcp', file));
  }

  // 5. Copy neural model runtime & weight modules with explicit open-source transparency headers.
  for (const { file, role } of MODEL_SCRIPTS) {
    const raw = await readFile(join(modScriptsDir, file), 'utf8');
    const content = raw.startsWith('-- Constant Mind — ') ? raw : transparencyHeader(role, raw) + raw;
    await writeFile(join(out, 'scripts', 'dst_mcp', file), content, 'utf8');
  }

  // 6. Run strict security, zero-HTTP, and zero-jargon verification gate.
  const summary = await auditWorkshopBundle(out);
  return {
    outDir: out,
    strippedBlocks,
    hasCompiledIcon,
    ...summary,
  };
}

async function main() {
  const args = process.argv.slice(2);
  let outDir = defaultOut;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--out' && args[i + 1]) {
      outDir = resolve(args[++i]);
    } else if (args[i] === '--help' || args[i] === '-h') {
      console.log('Usage: node scripts/build-workshop.mjs [--out <dir>]');
      return;
    } else {
      throw new Error(`Unknown argument: ${args[i]}`);
    }
  }
  const result = await buildWorkshop({ rootDir: defaultRoot, outDir });
  console.log(`Built standalone Steam Workshop bundle: ${result.outDir}`);
  console.log(`  Stripped MCP blocks: ${result.strippedBlocks}`);
  console.log(`  Files: ${result.fileCount} (${(result.uncompressedBytes / 1024).toFixed(1)} KB raw, ${(result.zippedBytes / 1024).toFixed(1)} KB zipped)`);
  console.log(`  Security/Jargon Audit: PASS (0 QueryServer, 0 127.0.0.1, 0 MCP ports, 0 Hz/AG jargon)`);
  if (!result.hasCompiledIcon) {
    console.log('  Note: modicon.tex not found yet — compile assets/workshop/modicon_256.png via Don\'t Starve Mod Tools / ktech before Steam upload.');
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(error => {
    console.error(`Workshop build failed: ${error.message}`);
    process.exitCode = 1;
  });
}
