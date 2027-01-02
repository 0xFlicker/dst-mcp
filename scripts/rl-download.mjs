#!/usr/bin/env node
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { localRoot } from './paths.mjs';
import {
  DEFAULT_HF_BASE_URL,
  DEFAULT_HF_REPO,
  DEFAULT_IDLE_TIMEOUT_MS,
  MAX_CHECKPOINT_BYTES,
  MAX_MANIFEST_BYTES,
  UsageError,
  buildResolveUrl,
  downloadVerifiedCheckpoint,
  fetchWithSafeRedirects,
  readChunkWithTimeout,
  recordHubDownload,
  sanitizeUrlForError,
  validateAuthToken,
  validateRemotePath,
  validateRepoId,
  validateRevision,
} from './map-download.mjs';

export const DEFAULT_RL_HF_REVISION = 'native-rl-v1.2';
const ALLOWED_SPECIALISTS = new Set(['overworld', 'caves', 'ag', 'all']);
const SHA256_HEX = /^[0-9a-f]{64}$/;

export function validateSpecialist(spec) {
  if (typeof spec !== 'string' || !ALLOWED_SPECIALISTS.has(spec)) {
    throw new UsageError(`Invalid --specialist ${JSON.stringify(spec)}: expected overworld, caves, ag, or all`);
  }
  return spec;
}

export function parseRlDownloadArgs(argv = [], env = process.env) {
  const opts = {
    specialist: 'all',
    outDir: path.join(localRoot, 'native_rl_models'),
    repo: (typeof env?.DST_RL_HF_REPO === 'string' && env.DST_RL_HF_REPO.trim()) || DEFAULT_HF_REPO,
    revision: (typeof env?.DST_RL_HF_REVISION === 'string' && env.DST_RL_HF_REVISION.trim()) || DEFAULT_RL_HF_REVISION,
    force: false,
    help: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const raw = argv[i];
    if (raw === '--help' || raw === '-h') { opts.help = true; continue; }
    if (raw === '--force') { opts.force = true; continue; }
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
    if (flag === '--specialist') opts.specialist = takeValue();
    else if (flag === '--out-dir') {
      const val = takeValue();
      if (!val.trim()) throw new UsageError('Missing value for --out-dir');
      opts.outDir = path.resolve(val);
    } else if (flag === '--repo') opts.repo = takeValue();
    else if (flag === '--revision') opts.revision = takeValue();
    else throw new UsageError(`Unknown argument: ${raw}`);
  }
  if (!opts.help) {
    opts.specialist = validateSpecialist(opts.specialist);
    opts.repo = validateRepoId(opts.repo);
    opts.revision = validateRevision(opts.revision);
  }
  return opts;
}

export function formatRlUsage() {
  return [
    'Usage: npm run rl:download -- [options]',
    '',
    'Downloads verified full-size dst_native_v1.2 CUDA checkpoints (Overworld, Caves,',
    'Ancient Guardian) from Hugging Face Hub into .local/native_rl_models/ with SHA-256',
    'verification and atomic no-clobber writes.',
    '',
    'Options:',
    '  --specialist <overworld|caves|ag|all>  Specialists to download (default: all)',
    '  --out-dir <path>                       Target directory (default: .local/native_rl_models)',
    `  --repo <owner/name>                    Hugging Face model repo (default: ${DEFAULT_HF_REPO})`,
    `  --revision <ref>                       Git tag, branch, or commit SHA (default: ${DEFAULT_RL_HF_REVISION})`,
    '  --force                                Overwrite differing local checkpoints',
    '  -h, --help                             Show this help text',
  ].join('\n');
}

export async function fetchRlManifestFiles({
  baseUrl = DEFAULT_HF_BASE_URL,
  repo,
  revision,
  specialists,
  fetchImpl = fetch,
  token = '',
  timeoutMs = DEFAULT_IDLE_TIMEOUT_MS,
  allowHttpLoopback = false,
}) {
  const manifestUrl = buildResolveUrl(baseUrl, repo, revision, 'native_rl/manifest.json', {
    allowHttpLoopback,
    prefix: 'native_rl/',
  });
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
  if (!response.body) throw new Error(`Empty response body fetching ${sanitized}`);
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
  const parsed = JSON.parse(Buffer.concat(chunks, total).toString('utf8'));
  if (!parsed || typeof parsed !== 'object' || !parsed.files || typeof parsed.files !== 'object') {
    throw new Error('native_rl/manifest.json missing required "files" object');
  }
  const out = {};
  for (const key of specialists) {
    const entry = parsed.files[key];
    if (!entry || typeof entry !== 'object') {
      throw new Error(`native_rl/manifest.json missing specialist entry: ${key}`);
    }
    const expectedFilename = `${key}.pt`;
    if (entry.filename !== expectedFilename) {
      throw new Error(`Manifest filename mismatch for ${key}: expected ${expectedFilename}, got ${JSON.stringify(entry.filename)}`);
    }
    const remotePath = validateRemotePath(entry.remote_path, 'native_rl/');
    const sha256 = typeof entry.sha256 === 'string' ? entry.sha256.toLowerCase() : '';
    if (!SHA256_HEX.test(sha256)) {
      throw new Error(`Manifest has invalid sha256 for ${key}: ${JSON.stringify(entry.sha256)}`);
    }
    if (!Number.isSafeInteger(entry.bytes) || entry.bytes <= 0 || entry.bytes > MAX_CHECKPOINT_BYTES) {
      throw new Error(`Manifest has invalid byte size for ${key}: ${JSON.stringify(entry.bytes)}`);
    }
    out[key] = {
      remotePath,
      remotePrefix: 'native_rl/',
      filename: expectedFilename,
      sha256,
      bytes: entry.bytes,
    };
  }
  return out;
}

export async function downloadRlCheckpoints({
  specialist = 'all',
  outDir = path.join(localRoot, 'native_rl_models'),
  repo = DEFAULT_HF_REPO,
  revision = DEFAULT_RL_HF_REVISION,
  force = false,
  baseUrl = DEFAULT_HF_BASE_URL,
  fetchImpl = fetch,
  env = process.env,
  timeoutMs = DEFAULT_IDLE_TIMEOUT_MS,
  allowHttpLoopback = false,
  log = console.log,
  warn = console.warn,
} = {}) {
  const validSpec = validateSpecialist(specialist);
  const validRepo = validateRepoId(repo);
  const validRev = validateRevision(revision);
  const keys = validSpec === 'all' ? ['overworld', 'caves', 'ag'] : [validSpec];
  const token = validateAuthToken(env?.HF_TOKEN) || validateAuthToken(env?.HUGGING_FACE_HUB_TOKEN);

  const fileSpecs = await fetchRlManifestFiles({
    baseUrl,
    repo: validRepo,
    revision: validRev,
    specialists: keys,
    fetchImpl,
    token,
    timeoutMs,
    allowHttpLoopback,
  });

  const results = [];
  for (const key of keys) {
    const res = await downloadVerifiedCheckpoint({
      shard: key,
      spec: fileSpecs[key],
      outDir,
      baseUrl,
      repo: validRepo,
      revision: validRev,
      force,
      fetchImpl,
      token,
      timeoutMs,
      allowHttpLoopback,
      log: msg => log(msg.replace('[map:download]', '[rl:download]')),
      warn: msg => warn(msg.replace('[map:download]', '[rl:download]')),
    });
    results.push({ specialist: key, ...res });
  }
  if (results.some(r => r.status === 'downloaded')) {
    await recordHubDownload({
      baseUrl,
      repo: validRepo,
      revision: validRev,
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
    const opts = parseRlDownloadArgs(process.argv.slice(2));
    if (opts.help) {
      console.log(formatRlUsage());
      process.exit(0);
    }
    await downloadRlCheckpoints(opts);
  } catch (err) {
    console.error(`[rl:download] ${err.message}`);
    process.exit(err instanceof UsageError ? 2 : 1);
  }
}
