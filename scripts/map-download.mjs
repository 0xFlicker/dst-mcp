#!/usr/bin/env node
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { localRoot } from './paths.mjs';

export const DEFAULT_HF_REPO = '0xflicker/dst-mcp-models';
export const DEFAULT_HF_REVISION = 'map-unet-v1';
export const DEFAULT_HF_BASE_URL = 'https://huggingface.co';
export const MAX_CHECKPOINT_BYTES = 512 * 1024 * 1024;
export const MAX_MANIFEST_BYTES = 1024 * 1024;
export const MAX_REDIRECTS = 10;
export const DEFAULT_IDLE_TIMEOUT_MS = 30_000;

export const PINNED_MAP_UNET_RELEASE = Object.freeze({
  repo: DEFAULT_HF_REPO,
  revision: DEFAULT_HF_REVISION,
  taxonomyHash: '3ad1b680272899b5',
  files: Object.freeze({
    surface: Object.freeze({
      remotePath: 'map_unet/surface_unet.pt',
      filename: 'surface_unet.pt',
      sha256: '35323388ad4320f203f08167bb839beeaf2285f12a873862952248d933695036',
      bytes: 39073724,
    }),
    caves: Object.freeze({
      remotePath: 'map_unet/caves_unet.pt',
      filename: 'caves_unet.pt',
      sha256: '0964a8d40f0082e9440633c8cb8cc3966c0ac1c977a6f5b22e774d134a5e237f',
      bytes: 39065070,
    }),
  }),
});

const ALLOWED_SHARDS = new Set(['surface', 'caves', 'both']);
const REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308]);
const SAFE_REPO_SEGMENT = /^[A-Za-z0-9._-]+$/;
const SAFE_REV_SEGMENT = /^[A-Za-z0-9._-]+$/;
const SAFE_REMOTE_PATH = /^map_unet\/[A-Za-z0-9._-]+$/;
const SHA256_HEX = /^[0-9a-f]{64}$/;

export class UsageError extends Error {
  constructor(message) {
    super(message);
    this.name = 'UsageError';
  }
}

export function validateRepoId(repo) {
  if (typeof repo !== 'string') throw new UsageError('Invalid --repo: expected <owner>/<name>');
  const trimmed = repo.trim();
  const parts = trimmed.split('/');
  if (parts.length !== 2) {
    throw new UsageError(`Invalid --repo ${JSON.stringify(repo)}: expected <owner>/<name>`);
  }
  for (const part of parts) {
    if (!SAFE_REPO_SEGMENT.test(part) || part === '.' || part === '..') {
      throw new UsageError(`Invalid --repo ${JSON.stringify(repo)}: unsafe segment ${JSON.stringify(part)}`);
    }
  }
  return trimmed;
}

export function validateRevision(revision) {
  if (typeof revision !== 'string') throw new UsageError('Invalid --revision: expected non-empty git ref');
  const trimmed = revision.trim();
  if (!trimmed || trimmed.startsWith('/') || trimmed.endsWith('/')) {
    throw new UsageError(`Invalid --revision ${JSON.stringify(revision)}`);
  }
  const parts = trimmed.split('/');
  for (const part of parts) {
    if (!part || !SAFE_REV_SEGMENT.test(part) || part === '.' || part === '..') {
      throw new UsageError(`Invalid --revision ${JSON.stringify(revision)}: unsafe segment ${JSON.stringify(part)}`);
    }
  }
  return trimmed;
}

export function validateShard(shard) {
  if (typeof shard !== 'string' || !ALLOWED_SHARDS.has(shard)) {
    throw new UsageError(`Invalid --shard ${JSON.stringify(shard)}: expected surface, caves, or both`);
  }
  return shard;
}

function validateRemotePath(remotePath) {
  if (typeof remotePath !== 'string' || !SAFE_REMOTE_PATH.test(remotePath)) {
    throw new Error(`Invalid manifest remote_path: ${JSON.stringify(remotePath)}`);
  }
  const base = remotePath.slice('map_unet/'.length);
  if (base === '.' || base === '..') {
    throw new Error(`Invalid manifest remote_path: ${JSON.stringify(remotePath)}`);
  }
  return remotePath;
}

function isLoopbackHost(hostname) {
  return hostname === '127.0.0.1' || hostname === 'localhost' || hostname === '[::1]' || hostname === '::1';
}

function assertAllowedUrl(url, { allowHttpLoopback = false } = {}) {
  if (url.protocol === 'https:') return;
  if (allowHttpLoopback && url.protocol === 'http:' && isLoopbackHost(url.hostname)) return;
  throw new Error(`Refusing disallowed URL scheme/host: ${url.protocol}//${url.host}`);
}

function sanitizeUrlForError(url) {
  return `${url.origin}${url.pathname}`;
}

export function buildResolveUrl(baseUrl, repo, revision, remotePath, { allowHttpLoopback = false } = {}) {
  const validRepo = validateRepoId(repo);
  const validRev = validateRevision(revision);
  const validPath = validateRemotePath(remotePath);
  const base = new URL(baseUrl);
  assertAllowedUrl(base, { allowHttpLoopback });
  const encodedRepo = validRepo.split('/').map(encodeURIComponent).join('/');
  const encodedRev = validRev.split('/').map(encodeURIComponent).join('/');
  const encodedPath = validPath.split('/').map(encodeURIComponent).join('/');
  return new URL(`/${encodedRepo}/resolve/${encodedRev}/${encodedPath}`, base.origin);
}

export function parseDownloadArgs(argv = [], env = process.env) {
  const opts = {
    shard: 'both',
    outDir: path.join(localRoot, 'map_model'),
    repo: (typeof env?.DST_MAP_HF_REPO === 'string' && env.DST_MAP_HF_REPO.trim()) || DEFAULT_HF_REPO,
    revision: (typeof env?.DST_MAP_HF_REVISION === 'string' && env.DST_MAP_HF_REVISION.trim()) || DEFAULT_HF_REVISION,
    force: false,
    help: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const raw = argv[i];
    if (raw === '--help' || raw === '-h') {
      opts.help = true;
      continue;
    }
    if (raw === '--force') {
      opts.force = true;
      continue;
    }
    let flag = raw;
    let inlineVal = null;
    const eq = raw.indexOf('=');
    if (raw.startsWith('--') && eq !== -1) {
      flag = raw.slice(0, eq);
      inlineVal = raw.slice(eq + 1);
    }
    const takeValue = () => {
      if (inlineVal !== null) return inlineVal;
      if (i + 1 >= argv.length) throw new UsageError(`Missing value for ${flag}`);
      const next = argv[i + 1];
      if (next.startsWith('--')) throw new UsageError(`Missing value for ${flag}`);
      i += 1;
      return next;
    };
    if (flag === '--shard') {
      opts.shard = takeValue();
    } else if (flag === '--out-dir') {
      const val = takeValue();
      if (!val.trim()) throw new UsageError('Missing value for --out-dir');
      opts.outDir = path.resolve(val);
    } else if (flag === '--repo') {
      opts.repo = takeValue();
    } else if (flag === '--revision') {
      opts.revision = takeValue();
    } else {
      throw new UsageError(`Unknown argument: ${raw}`);
    }
  }

  if (!opts.help) {
    opts.shard = validateShard(opts.shard);
    opts.repo = validateRepoId(opts.repo);
    opts.revision = validateRevision(opts.revision);
  }
  return opts;
}

export function formatUsage() {
  return [
    'Usage: npm run map:download -- [options]',
    '',
    'Downloads verified MapUNet Overworld & Caves checkpoints from Hugging Face Hub',
    'into .local/map_model/ with SHA-256 integrity checking and atomic file writes.',
    '',
    'Options:',
    '  --shard <surface|caves|both>  Shards to download (default: both)',
    '  --out-dir <path>              Target directory (default: .local/map_model)',
    `  --repo <owner/name>           Hugging Face model repo (default: ${DEFAULT_HF_REPO})`,
    `  --revision <ref>              Git tag, branch, or commit SHA (default: ${DEFAULT_HF_REVISION})`,
    '  --force                       Re-download even if existing file matches SHA-256',
    '  -h, --help                    Show this help text',
  ].join('\n');
}

function shouldSendAuthHeader(url, initialUrl, { token, allowHttpLoopback = false } = {}) {
  if (!token) return false;
  if (url.origin !== initialUrl.origin) return false;
  if (url.protocol === 'https:' && (url.hostname === 'huggingface.co' || url.hostname === 'hf.co')) {
    return true;
  }
  if (allowHttpLoopback && url.protocol === 'http:' && isLoopbackHost(url.hostname)) {
    return true;
  }
  return false;
}

export async function fetchWithSafeRedirects(
  initialUrl,
  {
    fetchImpl = fetch,
    token = '',
    timeoutMs = DEFAULT_IDLE_TIMEOUT_MS,
    maxRedirects = MAX_REDIRECTS,
    allowHttpLoopback = false,
  } = {},
) {
  const startUrl = initialUrl instanceof URL ? initialUrl : new URL(initialUrl);
  assertAllowedUrl(startUrl, { allowHttpLoopback });

  let currentUrl = startUrl;
  for (let hop = 0; hop <= maxRedirects; hop += 1) {
    assertAllowedUrl(currentUrl, { allowHttpLoopback });
    const headers = { 'User-Agent': 'dst-mcp-map-download/1.0' };
    if (shouldSendAuthHeader(currentUrl, startUrl, { token, allowHttpLoopback })) {
      headers.Authorization = `Bearer ${token}`;
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(new Error(`Request timed out after ${timeoutMs}ms`)), timeoutMs);
    let res;
    try {
      res = await fetchImpl(currentUrl.toString(), {
        method: 'GET',
        headers,
        redirect: 'manual',
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timer);
    }

    if (REDIRECT_STATUSES.has(res.status)) {
      const loc = res.headers.get('location');
      await res.body?.cancel().catch(() => {});
      if (!loc) {
        throw new Error(`Redirect (${res.status}) missing Location header at ${sanitizeUrlForError(currentUrl)}`);
      }
      if (hop === maxRedirects) {
        throw new Error(`Too many redirects (>${maxRedirects}) fetching ${sanitizeUrlForError(startUrl)}`);
      }
      currentUrl = new URL(loc, currentUrl);
      continue;
    }

    if (!res.ok) {
      await res.body?.cancel().catch(() => {});
      throw new Error(`HTTP ${res.status} downloading ${sanitizeUrlForError(currentUrl)}`);
    }
    return { response: res, finalUrl: currentUrl, controller };
  }
  throw new Error(`Too many redirects (>${maxRedirects}) fetching ${sanitizeUrlForError(startUrl)}`);
}

async function readChunkWithTimeout(reader, controller, timeoutMs) {
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort(new Error(`Download stalled for ${timeoutMs}ms`));
  }, timeoutMs);
  try {
    return await reader.read();
  } catch (err) {
    if (timedOut) {
      throw new Error(`Download stalled for ${timeoutMs}ms`);
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

export async function sha256File(filePath) {
  const hash = crypto.createHash('sha256');
  let bytes = 0;
  const fh = await fs.promises.open(filePath, 'r');
  try {
    const buf = Buffer.allocUnsafe(256 * 1024);
    while (true) {
      const { bytesRead } = await fh.read(buf, 0, buf.length, null);
      if (bytesRead === 0) break;
      bytes += bytesRead;
      hash.update(buf.subarray(0, bytesRead));
    }
  } finally {
    await fh.close();
  }
  return { sha256: hash.digest('hex'), bytes };
}

export async function fetchManifestFiles({
  baseUrl = DEFAULT_HF_BASE_URL,
  repo,
  revision,
  shards,
  fetchImpl = fetch,
  token = '',
  timeoutMs = DEFAULT_IDLE_TIMEOUT_MS,
  allowHttpLoopback = false,
}) {
  const manifestUrl = buildResolveUrl(baseUrl, repo, revision, 'map_unet/manifest.json', { allowHttpLoopback });
  const { response, controller } = await fetchWithSafeRedirects(manifestUrl, {
    fetchImpl,
    token,
    timeoutMs,
    allowHttpLoopback,
  });
  const clRaw = response.headers.get('content-length');
  if (clRaw !== null) {
    const cl = Number(clRaw);
    if (Number.isFinite(cl) && cl > MAX_MANIFEST_BYTES) {
      controller.abort();
      await response.body?.cancel().catch(() => {});
      throw new Error(`Manifest exceeds maximum allowed size (${MAX_MANIFEST_BYTES} bytes)`);
    }
  }
  if (!response.body) {
    throw new Error(`Empty response body fetching ${sanitizeUrlForError(manifestUrl)}`);
  }

  const reader = response.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await readChunkWithTimeout(reader, controller, timeoutMs);
      if (done) break;
      const buf = Buffer.from(value);
      total += buf.byteLength;
      if (total > MAX_MANIFEST_BYTES) {
        controller.abort();
        throw new Error(`Manifest exceeds maximum allowed size (${MAX_MANIFEST_BYTES} bytes)`);
      }
      chunks.push(buf);
    }
  } catch (err) {
    controller.abort();
    await reader.cancel().catch(() => {});
    throw err;
  }

  let parsed;
  try {
    parsed = JSON.parse(Buffer.concat(chunks, total).toString('utf8'));
  } catch (err) {
    throw new Error(`Invalid JSON in manifest.json: ${err.message}`);
  }
  if (!parsed || typeof parsed !== 'object' || !parsed.files || typeof parsed.files !== 'object') {
    throw new Error('Manifest missing required "files" object');
  }

  const out = {};
  for (const shard of shards) {
    const entry = parsed.files[shard];
    if (!entry || typeof entry !== 'object') {
      throw new Error(`Manifest missing required shard entry: ${shard}`);
    }
    const expectedFilename = `${shard}_unet.pt`;
    if (entry.filename !== expectedFilename) {
      throw new Error(`Manifest filename mismatch for ${shard}: expected ${expectedFilename}, got ${JSON.stringify(entry.filename)}`);
    }
    const remotePath = validateRemotePath(entry.remote_path);
    const sha256 = typeof entry.sha256 === 'string' ? entry.sha256.toLowerCase() : '';
    if (!SHA256_HEX.test(sha256)) {
      throw new Error(`Manifest has invalid sha256 for ${shard}: ${JSON.stringify(entry.sha256)}`);
    }
    if (!Number.isSafeInteger(entry.bytes) || entry.bytes <= 0 || entry.bytes > MAX_CHECKPOINT_BYTES) {
      throw new Error(`Manifest has invalid byte size for ${shard}: ${JSON.stringify(entry.bytes)}`);
    }
    out[shard] = {
      remotePath,
      filename: expectedFilename,
      sha256,
      bytes: entry.bytes,
    };
  }
  return out;
}

export async function downloadVerifiedCheckpoint({
  shard,
  spec,
  outDir,
  baseUrl = DEFAULT_HF_BASE_URL,
  repo,
  revision,
  force = false,
  fetchImpl = fetch,
  token = '',
  timeoutMs = DEFAULT_IDLE_TIMEOUT_MS,
  allowHttpLoopback = false,
  log = console.log,
}) {
  await fs.promises.mkdir(outDir, { recursive: true });
  const destPath = path.join(outDir, spec.filename);

  let existingStat = null;
  try {
    existingStat = await fs.promises.lstat(destPath);
  } catch (err) {
    if (err?.code !== 'ENOENT') throw err;
  }
  if (existingStat) {
    if (existingStat.isSymbolicLink()) {
      throw new Error(`Refusing to overwrite symbolic link at ${destPath}`);
    }
    if (!existingStat.isFile()) {
      throw new Error(`Target path exists and is not a regular file: ${destPath}`);
    }
    if (!force && existingStat.size === spec.bytes) {
      const existing = await sha256File(destPath);
      if (existing.sha256 === spec.sha256 && existing.bytes === spec.bytes) {
        log(`[map:download] ${spec.filename} already verified (${spec.bytes} bytes, sha256=${spec.sha256.slice(0, 12)}...)`);
        return { shard, status: 'up_to_date', path: destPath, bytes: spec.bytes, sha256: spec.sha256 };
      }
    }
  }

  const url = buildResolveUrl(baseUrl, repo, revision, spec.remotePath, { allowHttpLoopback });
  log(`[map:download] Fetching ${spec.filename} (${(spec.bytes / (1024 * 1024)).toFixed(1)} MiB) from ${repo}@${revision}...`);
  const { response, controller } = await fetchWithSafeRedirects(url, {
    fetchImpl,
    token,
    timeoutMs,
    allowHttpLoopback,
  });

  const contentEncoding = (response.headers.get('content-encoding') || '').trim().toLowerCase();
  const contentLengthRaw = response.headers.get('content-length');
  if ((!contentEncoding || contentEncoding === 'identity') && contentLengthRaw !== null) {
    const contentLength = Number(contentLengthRaw);
    if (!Number.isSafeInteger(contentLength) || contentLength <= 0 || contentLength > MAX_CHECKPOINT_BYTES) {
      controller.abort();
      await response.body?.cancel().catch(() => {});
      throw new Error(`Invalid Content-Length (${contentLengthRaw}) for ${spec.filename}`);
    }
    if (contentLength !== spec.bytes) {
      controller.abort();
      await response.body?.cancel().catch(() => {});
      throw new Error(`Size mismatch for ${spec.filename}: Content-Length=${contentLength}, expected ${spec.bytes}`);
    }
  }
  if (!response.body) {
    throw new Error(`Empty response body downloading ${spec.filename}`);
  }

  const tmpPath = path.join(outDir, `.${spec.filename}.${process.pid}.${crypto.randomBytes(6).toString('hex')}.tmp`);
  const hash = crypto.createHash('sha256');
  const reader = response.body.getReader();
  let fh = null;
  let committed = false;
  let received = 0;

  try {
    fh = await fs.promises.open(tmpPath, 'wx');
    while (true) {
      const { done, value } = await readChunkWithTimeout(reader, controller, timeoutMs);
      if (done) break;
      const chunk = Buffer.from(value);
      received += chunk.byteLength;
      if (received > spec.bytes || received > MAX_CHECKPOINT_BYTES) {
        controller.abort();
        throw new Error(`Download for ${spec.filename} exceeded expected size (${spec.bytes} bytes)`);
      }
      hash.update(chunk);
      let offset = 0;
      while (offset < chunk.byteLength) {
        const { bytesWritten } = await fh.write(chunk, offset, chunk.byteLength - offset);
        if (bytesWritten <= 0) throw new Error(`Short write while saving ${spec.filename}`);
        offset += bytesWritten;
      }
    }
    if (received !== spec.bytes) {
      throw new Error(`Truncated download for ${spec.filename}: received ${received} bytes, expected ${spec.bytes}`);
    }
    const digest = hash.digest('hex');
    if (digest !== spec.sha256) {
      throw new Error(`SHA-256 mismatch for ${spec.filename}: expected ${spec.sha256}, got ${digest}`);
    }
    await fh.close();
    fh = null;
    await fs.promises.rename(tmpPath, destPath);
    committed = true;
    log(`[map:download] Verified ${spec.filename} (${received} bytes, sha256=${digest.slice(0, 12)}...) -> ${destPath}`);
    return { shard, status: 'downloaded', path: destPath, bytes: received, sha256: digest };
  } catch (err) {
    controller.abort();
    await reader.cancel().catch(() => {});
    throw err;
  } finally {
    if (fh !== null) {
      await fh.close().catch(() => {});
    }
    if (!committed) {
      await fs.promises.rm(tmpPath, { force: true }).catch(() => {});
    }
  }
}

export async function downloadMapCheckpoints({
  shard = 'both',
  outDir = path.join(localRoot, 'map_model'),
  repo = DEFAULT_HF_REPO,
  revision = DEFAULT_HF_REVISION,
  force = false,
  baseUrl = DEFAULT_HF_BASE_URL,
  fetchImpl = fetch,
  env = process.env,
  timeoutMs = DEFAULT_IDLE_TIMEOUT_MS,
  allowHttpLoopback = false,
  log = console.log,
} = {}) {
  const validShard = validateShard(shard);
  const validRepo = validateRepoId(repo);
  const validRev = validateRevision(revision);
  const shards = validShard === 'both' ? ['surface', 'caves'] : [validShard];
  const token = (typeof env?.HF_TOKEN === 'string' && env.HF_TOKEN.trim())
    || (typeof env?.HUGGING_FACE_HUB_TOKEN === 'string' && env.HUGGING_FACE_HUB_TOKEN.trim())
    || '';

  const usePinned = (
    validRepo === PINNED_MAP_UNET_RELEASE.repo
    && validRev === PINNED_MAP_UNET_RELEASE.revision
    && baseUrl === DEFAULT_HF_BASE_URL
  );
  const fileSpecs = usePinned
    ? PINNED_MAP_UNET_RELEASE.files
    : await fetchManifestFiles({
        baseUrl,
        repo: validRepo,
        revision: validRev,
        shards,
        fetchImpl,
        token,
        timeoutMs,
        allowHttpLoopback,
      });

  const results = [];
  for (const s of shards) {
    const res = await downloadVerifiedCheckpoint({
      shard: s,
      spec: fileSpecs[s],
      outDir,
      baseUrl,
      repo: validRepo,
      revision: validRev,
      force,
      fetchImpl,
      token,
      timeoutMs,
      allowHttpLoopback,
      log,
    });
    results.push(res);
  }
  return results;
}

const isMain = process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;
if (isMain) {
  try {
    const opts = parseDownloadArgs(process.argv.slice(2));
    if (opts.help) {
      console.log(formatUsage());
      process.exit(0);
    }
    await downloadMapCheckpoints(opts);
  } catch (err) {
    console.error(`[map:download] ${err.message}`);
    process.exit(err instanceof UsageError ? 2 : 1);
  }
}
