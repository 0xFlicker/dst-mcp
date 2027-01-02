#!/usr/bin/env node
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { localRoot, projectRoot } from './paths.mjs';

export const DEFAULT_HF_REPO = '0xflicker/dst-mcp-models';
export const DEFAULT_HF_REVISION = 'map-unet-v3';
export const DEFAULT_HF_BASE_URL = 'https://huggingface.co';
export const MAX_CHECKPOINT_BYTES = 512 * 1024 * 1024;
export const MAX_MANIFEST_BYTES = 1024 * 1024;
export const MAX_REDIRECTS = 10;
export const DEFAULT_IDLE_TIMEOUT_MS = 30_000;

export const DEFAULT_TRACKING_TIMEOUT_MS = 5_000;

export const PINNED_MAP_UNET_RELEASE = Object.freeze({
  repo: DEFAULT_HF_REPO,
  revision: DEFAULT_HF_REVISION,
  trackingRevision: DEFAULT_HF_REVISION,
  taxonomyHash: 'f45853067b132027',
  files: Object.freeze({
    surface: Object.freeze({
      remotePath: 'map_unet/surface_unet_v3.pt',
      filename: 'surface_unet_v3.pt',
      sha256: '65246a7be87653c4c664299b96c3add85577f86acdfee874aeb52f683f9d433d',
      bytes: 39087121,
    }),
    caves: Object.freeze({
      remotePath: 'map_unet/caves_unet_v3.pt',
      filename: 'caves_unet_v3.pt',
      sha256: 'bb74be580d6b1d4770d70dd59f039dcc15ec9d06032b05513bc0000af8df5c2d',
      bytes: 39067715,
    }),
  }),
});

const ALLOWED_SHARDS = new Set(['surface', 'caves', 'both']);
const ALLOWED_HTTP_METHODS = new Set(['GET', 'HEAD']);
const REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308]);
const SAFE_REPO_SEGMENT = /^[A-Za-z0-9._-]+$/;
const SAFE_REV_SEGMENT = /^[A-Za-z0-9._-]+$/;
const SAFE_REMOTE_PATH = /^(?:map_unet|native_rl)\/[A-Za-z0-9._-]+$/;
const SHA256_HEX = /^[0-9a-f]{64}$/;
const SAFE_TOKEN_CHARS = /^[\x21-\x7e]+$/;
const DARWIN_SYSTEM_LINKS = new Set(['/var', '/tmp', '/etc']);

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

export function validateRemotePath(remotePath, prefix = 'map_unet/') {
  if (typeof remotePath !== 'string' || !SAFE_REMOTE_PATH.test(remotePath) || !remotePath.startsWith(prefix)) {
    throw new Error(`Invalid manifest remote_path: ${JSON.stringify(remotePath)}`);
  }
  const base = remotePath.slice(prefix.length);
  if (base === '.' || base === '..') {
    throw new Error(`Invalid manifest remote_path: ${JSON.stringify(remotePath)}`);
  }
  return remotePath;
}

export function validateAuthToken(rawToken) {
  if (rawToken == null || rawToken === '') return '';
  if (typeof rawToken !== 'string') {
    throw new Error('Invalid HF_TOKEN: expected string');
  }
  const trimmed = rawToken.trim();
  if (!trimmed) return '';
  if (!SAFE_TOKEN_CHARS.test(trimmed)) {
    throw new Error('Invalid HF_TOKEN: token contains disallowed whitespace or control characters');
  }
  return trimmed;
}

function isLoopbackHost(hostname) {
  return hostname === '127.0.0.1' || hostname === 'localhost' || hostname === '[::1]' || hostname === '::1';
}

function assertAllowedUrl(url, { allowHttpLoopback = false } = {}) {
  if (url.username || url.password) {
    throw new Error('Refusing URL containing embedded credentials');
  }
  if (url.protocol === 'https:') return;
  if (allowHttpLoopback && url.protocol === 'http:' && isLoopbackHost(url.hostname)) return;
  throw new Error(`Refusing disallowed URL scheme/host: ${url.protocol}//${url.host}`);
}

export function sanitizeUrlForError(url) {
  return `${url.origin}${url.pathname}`;
}

function safeErrorCode(err) {
  const code = err?.cause?.code || err?.code || err?.name;
  return typeof code === 'string' && /^[A-Za-z0-9_.-]+$/.test(code) ? code : 'TransportError';
}

export function buildConfigUrl(baseUrl, repo, revision, { allowHttpLoopback = false } = {}) {
  const validRepo = validateRepoId(repo);
  const validRev = validateRevision(revision);
  const base = new URL(baseUrl);
  assertAllowedUrl(base, { allowHttpLoopback });
  const encodedRepo = validRepo.split('/').map(encodeURIComponent).join('/');
  const encodedRev = encodeURIComponent(validRev);
  return new URL(`/${encodedRepo}/resolve/${encodedRev}/config.json`, base.origin);
}

export function buildResolveUrl(baseUrl, repo, revision, remotePath, { allowHttpLoopback = false, prefix = 'map_unet/' } = {}) {
  const validRepo = validateRepoId(repo);
  const validRev = validateRevision(revision);
  const validPath = validateRemotePath(remotePath, prefix);
  const base = new URL(baseUrl);
  assertAllowedUrl(base, { allowHttpLoopback });
  const encodedRepo = validRepo.split('/').map(encodeURIComponent).join('/');
  // Hugging Face Hub expects the full revision (including slash-containing branches
  // such as `v2/rc1` or `refs/pr/2`) as a single percent-encoded path segment.
  const encodedRev = encodeURIComponent(validRev);
  const encodedPath = validPath.split('/').map(encodeURIComponent).join('/');
  return new URL(`/${encodedRepo}/resolve/${encodedRev}/${encodedPath}`, base.origin);
}

export function parseDownloadArgs(argv = [], env = process.env) {
  const opts = {
    shard: 'both',
    outDir: path.join(localRoot, 'map_model', 'v3'),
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
      if (next === '-h' || next.startsWith('--')) throw new UsageError(`Missing value for ${flag}`);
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
    'Downloads verified MapUNet v3 Overworld & Caves checkpoints from Hugging Face Hub',
    'into .local/map_model/v3/ with SHA-256 integrity checking and atomic file writes.',
    'Existing files matching the expected SHA-256 are skipped; differing existing',
    'checkpoints (such as locally trained models) are preserved unless --force is set.',
    '',
    'Options:',
    '  --shard <surface|caves|both>  Shards to download (default: both)',
    '  --out-dir <path>              Target directory (default: .local/map_model/v3)',
    `  --repo <owner/name>           Hugging Face model repo (default: ${DEFAULT_HF_REPO})`,
    `  --revision <ref>              Git tag, branch, or commit SHA (default: ${DEFAULT_HF_REVISION})`,
    '  --force                       Overwrite existing checkpoints even if contents differ',
    '  -h, --help                    Show this help text',
  ].join('\n');
}

function isWithinDir(targetPath, baseDir) {
  const rel = path.relative(baseDir, targetPath);
  return rel === '' || (!rel.startsWith('..') && !path.isAbsolute(rel));
}

async function isDarwinSystemRootLink(curPath) {
  if (process.platform !== 'darwin' || !DARWIN_SYSTEM_LINKS.has(curPath)) return false;
  try {
    const linkTarget = await fs.promises.readlink(curPath);
    return linkTarget === `private${curPath}` || linkTarget === `/private${curPath}`;
  } catch {
    return false;
  }
}

export async function assertSafeOutputDir(outDir, { managedRoot = projectRoot } = {}) {
  const resolvedOut = path.resolve(outDir);
  const resolvedManaged = path.resolve(managedRoot);
  const baseRoot = isWithinDir(resolvedOut, resolvedManaged)
    ? resolvedManaged
    : path.parse(resolvedOut).root;

  const rel = path.relative(baseRoot, resolvedOut);
  const segments = rel ? rel.split(path.sep).filter(Boolean) : [];

  const verifyComponents = async ({ requireExists }) => {
    let cur = baseRoot;
    for (const seg of segments) {
      cur = path.join(cur, seg);
      let st;
      try {
        st = await fs.promises.lstat(cur);
      } catch (err) {
        if (!requireExists && err?.code === 'ENOENT') break;
        throw err;
      }
      if (st.isSymbolicLink()) {
        if (await isDarwinSystemRootLink(cur)) continue;
        throw new Error(`Refusing to use symbolic link or junction in output directory path: ${cur}`);
      }
      if (!st.isDirectory()) {
        throw new Error(`Output directory path component is not a directory: ${cur}`);
      }
    }
  };

  await verifyComponents({ requireExists: false });
  await fs.promises.mkdir(resolvedOut, { recursive: true });
  await verifyComponents({ requireExists: true });
  return resolvedOut;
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
    method = 'GET',
    fetchImpl = fetch,
    token = '',
    timeoutMs = DEFAULT_IDLE_TIMEOUT_MS,
    totalTimeoutMs = null,
    maxRedirects = MAX_REDIRECTS,
    allowHttpLoopback = false,
  } = {},
) {
  if (!ALLOWED_HTTP_METHODS.has(method)) {
    throw new Error(`Unsupported HTTP method: ${JSON.stringify(method)}`);
  }
  const validToken = validateAuthToken(token);
  const startUrl = initialUrl instanceof URL ? initialUrl : new URL(initialUrl);
  assertAllowedUrl(startUrl, { allowHttpLoopback });

  const deadline = totalTimeoutMs !== null ? performance.now() + totalTimeoutMs : null;
  let currentUrl = startUrl;
  for (let hop = 0; hop <= maxRedirects; hop += 1) {
    assertAllowedUrl(currentUrl, { allowHttpLoopback });
    let hopTimeoutMs = timeoutMs;
    if (deadline !== null) {
      const remainingMs = deadline - performance.now();
      if (remainingMs <= 0) {
        throw new Error(`Request timed out after ${totalTimeoutMs}ms fetching ${sanitizeUrlForError(currentUrl)}`);
      }
      hopTimeoutMs = Math.min(hopTimeoutMs, remainingMs);
    }

    const headers = { 'User-Agent': 'dst-mcp-map-download/1.0' };
    if (shouldSendAuthHeader(currentUrl, startUrl, { token: validToken, allowHttpLoopback })) {
      headers.Authorization = `Bearer ${validToken}`;
    }

    const controller = new AbortController();
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      controller.abort(new Error(`Request timed out after ${hopTimeoutMs}ms`));
    }, hopTimeoutMs);
    let res;
    try {
      res = await fetchImpl(currentUrl.toString(), {
        method,
        headers,
        redirect: 'manual',
        signal: controller.signal,
      });
    } catch (err) {
      if (timedOut) {
        const reportedMs = deadline !== null ? totalTimeoutMs : timeoutMs;
        throw new Error(`Request timed out after ${reportedMs}ms fetching ${sanitizeUrlForError(currentUrl)}`);
      }
      throw new Error(`Network error (${safeErrorCode(err)}) fetching ${sanitizeUrlForError(currentUrl)}`);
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
      try {
        currentUrl = new URL(loc, currentUrl);
      } catch {
        throw new Error(`Invalid redirect Location header at ${sanitizeUrlForError(currentUrl)}`);
      }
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

export async function readChunkWithTimeout(reader, controller, timeoutMs, sanitizedUrl) {
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort(new Error(`Download stalled for ${timeoutMs}ms`));
  }, timeoutMs);
  try {
    return await reader.read();
  } catch (err) {
    if (timedOut) {
      throw new Error(`Download stalled for ${timeoutMs}ms while reading ${sanitizedUrl}`);
    }
    throw new Error(`Stream error (${safeErrorCode(err)}) while reading ${sanitizedUrl}`);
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
  const { response, finalUrl, controller } = await fetchWithSafeRedirects(manifestUrl, {
    fetchImpl,
    token,
    timeoutMs,
    allowHttpLoopback,
  });
  const sanitized = sanitizeUrlForError(finalUrl);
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
    throw new Error(`Empty response body fetching ${sanitized}`);
  }

  const reader = response.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await readChunkWithTimeout(reader, controller, timeoutMs, sanitized);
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
    const allowedFilenames = new Set([`${shard}_unet_v3.pt`, `${shard}_unet.pt`]);
    if (!allowedFilenames.has(entry.filename)) {
      throw new Error(`Manifest filename mismatch for ${shard}: expected ${shard}_unet_v3.pt or ${shard}_unet.pt, got ${JSON.stringify(entry.filename)}`);
    }
    const remotePath = validateRemotePath(entry.remote_path, 'map_unet/');
    const sha256 = typeof entry.sha256 === 'string' ? entry.sha256.toLowerCase() : '';
    if (!SHA256_HEX.test(sha256)) {
      throw new Error(`Manifest has invalid sha256 for ${shard}: ${JSON.stringify(entry.sha256)}`);
    }
    if (!Number.isSafeInteger(entry.bytes) || entry.bytes <= 0 || entry.bytes > MAX_CHECKPOINT_BYTES) {
      throw new Error(`Manifest has invalid byte size for ${shard}: ${JSON.stringify(entry.bytes)}`);
    }
    out[shard] = {
      remotePath,
      filename: entry.filename,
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
  warn = console.warn,
}) {
  const safeOutDir = await assertSafeOutputDir(outDir);
  const destPath = path.join(safeOutDir, spec.filename);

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
    if (!force) {
      if (existingStat.size === spec.bytes) {
        const existing = await sha256File(destPath);
        if (existing.sha256 === spec.sha256 && existing.bytes === spec.bytes) {
          log(`[map:download] ${spec.filename} already verified (${spec.bytes} bytes, sha256=${spec.sha256.slice(0, 12)}...)`);
          return { shard, status: 'up_to_date', path: destPath, bytes: spec.bytes, sha256: spec.sha256 };
        }
        throw new Error(
          `Refusing to overwrite existing ${destPath}: digest mismatch (local sha256=${existing.sha256.slice(0, 12)}..., expected ${spec.sha256.slice(0, 12)}...). Pass --force to replace or --out-dir to download elsewhere.`,
        );
      }
      throw new Error(
        `Refusing to overwrite existing ${destPath}: size mismatch (local ${existingStat.size} bytes, expected ${spec.bytes} bytes). Pass --force to replace or --out-dir to download elsewhere.`,
      );
    }
  }

  const url = buildResolveUrl(baseUrl, repo, revision, spec.remotePath, { allowHttpLoopback, prefix: spec.remotePrefix || 'map_unet/' });
  log(`[map:download] Fetching ${spec.filename} (${(spec.bytes / (1024 * 1024)).toFixed(1)} MiB) from ${repo}@${revision}...`);
  const { response, finalUrl, controller } = await fetchWithSafeRedirects(url, {
    fetchImpl,
    token,
    timeoutMs,
    allowHttpLoopback,
  });
  const sanitized = sanitizeUrlForError(finalUrl);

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

  const tmpPath = path.join(safeOutDir, `.${spec.filename}.${process.pid}.${crypto.randomBytes(6).toString('hex')}.tmp`);
  const hash = crypto.createHash('sha256');
  const reader = response.body.getReader();
  let fh = null;
  let tmpNeedsUnlink = false;
  let received = 0;

  try {
    fh = await fs.promises.open(tmpPath, 'wx');
    tmpNeedsUnlink = true;
    while (true) {
      const { done, value } = await readChunkWithTimeout(reader, controller, timeoutMs, sanitized);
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

    if (force) {
      await fs.promises.rename(tmpPath, destPath);
      tmpNeedsUnlink = false;
    } else {
      // Atomic no-replace publish: never clobber a checkpoint created concurrently
      // (e.g. by local training) while the download was in flight (F-009).
      try {
        await fs.promises.link(tmpPath, destPath);
      } catch (linkErr) {
        if (linkErr?.code === 'EEXIST') {
          let concurrentStat = null;
          try {
            concurrentStat = await fs.promises.lstat(destPath);
          } catch {}
          if (concurrentStat && !concurrentStat.isSymbolicLink() && concurrentStat.isFile() && concurrentStat.size === spec.bytes) {
            const concurrent = await sha256File(destPath);
            if (concurrent.sha256 === spec.sha256 && concurrent.bytes === spec.bytes) {
              log(`[map:download] ${spec.filename} already verified (${spec.bytes} bytes, sha256=${spec.sha256.slice(0, 12)}...)`);
              return { shard, status: 'up_to_date', path: destPath, bytes: spec.bytes, sha256: spec.sha256 };
            }
          }
          throw new Error(
            `Refusing to overwrite ${destPath} created during download. Pass --force to replace or --out-dir to download elsewhere.`,
          );
        }
        throw linkErr;
      }
    }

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
    if (tmpNeedsUnlink) {
      await fs.promises.rm(tmpPath, { force: true }).catch(rmErr => {
        warn(`[map:download] Warning: failed to remove temporary file ${tmpPath}: ${safeErrorCode(rmErr)}`);
      });
    }
  }
}

// Best-effort HEAD to root config.json so Hugging Face Hub counts this download
// (the Hub tracks GET/HEAD requests to config.json, not raw .pt weight files).
export async function recordHubDownload({
  baseUrl = DEFAULT_HF_BASE_URL,
  repo,
  revision,
  fetchImpl = fetch,
  token = '',
  timeoutMs = DEFAULT_IDLE_TIMEOUT_MS,
  allowHttpLoopback = false,
} = {}) {
  try {
    const configUrl = buildConfigUrl(baseUrl, repo, revision, { allowHttpLoopback });
    const trackingTimeoutMs = Math.min(timeoutMs, DEFAULT_TRACKING_TIMEOUT_MS);
    const { response } = await fetchWithSafeRedirects(configUrl, {
      method: 'HEAD',
      fetchImpl,
      token,
      timeoutMs: trackingTimeoutMs,
      totalTimeoutMs: trackingTimeoutMs,
      allowHttpLoopback,
    });
    await response.body?.cancel().catch(() => {});
    return true;
  } catch {
    return false;
  }
}

export async function downloadMapCheckpoints({
  shard = 'both',
  outDir = path.join(localRoot, 'map_model', 'v3'),
  repo = DEFAULT_HF_REPO,
  revision = DEFAULT_HF_REVISION,
  force = false,
  baseUrl = DEFAULT_HF_BASE_URL,
  fetchImpl = fetch,
  env = process.env,
  timeoutMs = DEFAULT_IDLE_TIMEOUT_MS,
  allowHttpLoopback = false,
  pinnedRelease = PINNED_MAP_UNET_RELEASE,
  log = console.log,
  warn = console.warn,
} = {}) {
  const validShard = validateShard(shard);
  const validRepo = validateRepoId(repo);
  const validRev = validateRevision(revision);
  const shards = validShard === 'both' ? ['surface', 'caves'] : [validShard];
  const token = validateAuthToken(env?.HF_TOKEN) || validateAuthToken(env?.HUGGING_FACE_HUB_TOKEN);

  const usePinned = Boolean(
    pinnedRelease
    && validRepo === pinnedRelease.repo
    && validRev === pinnedRelease.revision
    && baseUrl === DEFAULT_HF_BASE_URL,
  );
  const fileSpecs = usePinned
    ? pinnedRelease.files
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
      warn,
    });
    results.push(res);
  }
  if (results.some(r => r.status === 'downloaded')) {
    const trackingRev = usePinned ? (pinnedRelease.trackingRevision || validRev) : validRev;
    await recordHubDownload({
      baseUrl,
      repo: validRepo,
      revision: trackingRev,
      fetchImpl,
      token,
      timeoutMs,
      allowHttpLoopback,
    });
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
