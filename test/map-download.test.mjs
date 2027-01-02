import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {
  DEFAULT_HF_BASE_URL,
  DEFAULT_HF_REPO,
  DEFAULT_HF_REVISION,
  PINNED_MAP_UNET_RELEASE,
  UsageError,
  assertSafeOutputDir,
  buildConfigUrl,
  buildResolveUrl,
  downloadMapCheckpoints,
  parseDownloadArgs,
  recordHubDownload,
  sha256File,
} from '../scripts/map-download.mjs';

function sha256Buf(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

async function startServer(handler) {
  const srv = http.createServer(handler);
  await new Promise((resolve, reject) => {
    srv.once('error', reject);
    srv.listen(0, '127.0.0.1', resolve);
  });
  const { port } = srv.address();
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    close: () => new Promise(resolve => {
      srv.closeAllConnections?.();
      srv.close(() => resolve());
    }),
  };
}

test('parseDownloadArgs validates flags, defaults, slash-containing revisions, and rejects unsafe values', () => {
  const def = parseDownloadArgs([], {});
  assert.equal(def.shard, 'both');
  assert.equal(def.repo, DEFAULT_HF_REPO);
  assert.equal(def.revision, DEFAULT_HF_REVISION);
  assert.equal(def.force, false);
  assert.equal(def.help, false);

  const custom = parseDownloadArgs(
    ['--shard', 'caves', '--repo=alice/dst-models', '--revision', 'v2/rc1', '--force'],
    {},
  );
  assert.equal(custom.shard, 'caves');
  assert.equal(custom.repo, 'alice/dst-models');
  assert.equal(custom.revision, 'v2/rc1');
  assert.equal(custom.force, true);

  const help = parseDownloadArgs(['--help'], {});
  assert.equal(help.help, true);

  // Inline assignment still permits intentional dash-prefixed directory names
  const inlineDash = parseDownloadArgs(['--out-dir=-custom'], {});
  assert.equal(path.basename(inlineDash.outDir), '-custom');

  assert.throws(() => parseDownloadArgs(['--shard', 'ocean'], {}), UsageError);
  assert.throws(() => parseDownloadArgs(['--repo', '../evil'], {}), UsageError);
  assert.throws(() => parseDownloadArgs(['--repo', 'a/b/c'], {}), UsageError);
  assert.throws(() => parseDownloadArgs(['--revision', '../main'], {}), UsageError);
  assert.throws(() => parseDownloadArgs(['--out-dir'], {}), UsageError);
  assert.throws(() => parseDownloadArgs(['--out-dir', '--force'], {}), UsageError);
  assert.throws(() => parseDownloadArgs(['--out-dir', '-h'], {}), UsageError);
  assert.throws(() => parseDownloadArgs(['--bogus'], {}), UsageError);

  const url = buildResolveUrl(DEFAULT_HF_BASE_URL, '0xflicker/dst-mcp-models', 'map-unet-v2', 'map_unet/surface_unet.pt');
  assert.equal(
    url.toString(),
    'https://huggingface.co/0xflicker/dst-mcp-models/resolve/map-unet-v2/map_unet/surface_unet.pt',
  );
  // Slash-containing revisions MUST be percent-encoded as a single Hugging Face path segment (F-003)
  const branchUrl = buildResolveUrl(DEFAULT_HF_BASE_URL, '0xflicker/dst-mcp-models', 'v2/rc1', 'map_unet/surface_unet.pt');
  assert.equal(
    branchUrl.toString(),
    'https://huggingface.co/0xflicker/dst-mcp-models/resolve/v2%2Frc1/map_unet/surface_unet.pt',
  );
  const prUrl = buildResolveUrl(DEFAULT_HF_BASE_URL, '0xflicker/dst-mcp-models', 'refs/pr/2', 'map_unet/caves_unet.pt');
  assert.equal(
    prUrl.toString(),
    'https://huggingface.co/0xflicker/dst-mcp-models/resolve/refs%2Fpr%2F2/map_unet/caves_unet.pt',
  );
  assert.throws(
    () => buildResolveUrl('http://huggingface.co', '0xflicker/dst-mcp-models', 'map-unet-v1', 'map_unet/surface_unet.pt'),
    /disallowed URL scheme/,
  );
  assert.throws(
    () => buildResolveUrl('https://user:pass@huggingface.co', '0xflicker/dst-mcp-models', 'map-unet-v1', 'map_unet/surface_unet.pt'),
    /embedded credentials/,
  );

  // buildConfigUrl targets root config.json with identical single-segment revision encoding & URL validation
  assert.equal(
    buildConfigUrl(DEFAULT_HF_BASE_URL, '0xflicker/dst-mcp-models', 'main').toString(),
    'https://huggingface.co/0xflicker/dst-mcp-models/resolve/main/config.json',
  );
  assert.equal(
    buildConfigUrl(DEFAULT_HF_BASE_URL, '0xflicker/dst-mcp-models', 'v2/rc1').toString(),
    'https://huggingface.co/0xflicker/dst-mcp-models/resolve/v2%2Frc1/config.json',
  );
  assert.throws(
    () => buildConfigUrl('http://huggingface.co', '0xflicker/dst-mcp-models', 'main'),
    /disallowed URL scheme/,
  );
});

test('downloadMapCheckpoints verifies SHA-256 across relative + cross-origin redirects, strips auth off-origin, and preserves differing local models without --force', async () => {
  const surfaceBytes = Buffer.from('FAKE_SURFACE_CHECKPOINT_PAYLOAD_V1');
  const cavesBytes = Buffer.from('FAKE_CAVES_CHECKPOINT_PAYLOAD_V1');
  const manifest = {
    schema_version: 1,
    files: {
      surface: {
        remote_path: 'map_unet/surface_unet_v3.pt',
        filename: 'surface_unet_v3.pt',
        sha256: sha256Buf(surfaceBytes),
        bytes: surfaceBytes.length,
      },
      caves: {
        remote_path: 'map_unet/caves_unet_v3.pt',
        filename: 'caves_unet_v3.pt',
        sha256: sha256Buf(cavesBytes),
        bytes: cavesBytes.length,
      },
    },
  };

  const cdnAuthHeaders = [];
  const hubAuthHeaders = [];
  let downloadHits = 0;
  let configHeadHits = 0;

  const cdn = await startServer((req, res) => {
    cdnAuthHeaders.push(req.headers.authorization ?? null);
    const pathname = new URL(req.url, 'http://127.0.0.1').pathname;
    if (pathname === '/cdn/surface.pt') {
      downloadHits += 1;
      res.writeHead(200, { 'Content-Length': String(surfaceBytes.length) });
      res.end(surfaceBytes);
      return;
    }
    if (pathname === '/cdn/caves.pt') {
      downloadHits += 1;
      res.writeHead(200, { 'Content-Length': String(cavesBytes.length) });
      res.end(cavesBytes);
      return;
    }
    if (req.method === 'HEAD' && pathname === '/cdn/config.json') {
      configHeadHits += 1;
      res.writeHead(200, { 'Content-Type': 'application/json', 'Content-Length': '2' });
      res.end();
      return;
    }
    res.writeHead(404);
    res.end();
  });

  const hub = await startServer((req, res) => {
    hubAuthHeaders.push(req.headers.authorization ?? null);
    if (req.url === '/0xflicker/dst-mcp-models/resolve/map-unet-v3/map_unet/manifest.json') {
      res.writeHead(307, { Location: '/api/resolve-cache/manifest.json' });
      res.end();
      return;
    }
    if (req.url === '/api/resolve-cache/manifest.json') {
      const body = Buffer.from(JSON.stringify(manifest));
      res.writeHead(200, { 'Content-Type': 'application/json', 'Content-Length': String(body.length) });
      res.end(body);
      return;
    }
    if (req.url === '/0xflicker/dst-mcp-models/resolve/map-unet-v3/map_unet/surface_unet_v3.pt') {
      res.writeHead(302, { Location: `${cdn.baseUrl}/cdn/surface.pt?sig=redacted` });
      res.end();
      return;
    }
    if (req.url === '/0xflicker/dst-mcp-models/resolve/map-unet-v3/map_unet/caves_unet_v3.pt') {
      res.writeHead(302, { Location: `${cdn.baseUrl}/cdn/caves.pt?sig=redacted` });
      res.end();
      return;
    }
    if (req.method === 'HEAD' && req.url === '/0xflicker/dst-mcp-models/resolve/map-unet-v3/config.json') {
      res.writeHead(307, { Location: `${cdn.baseUrl}/cdn/config.json` });
      res.end();
      return;
    }
    res.writeHead(404);
    res.end();
  });

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dst-map-dl-'));
  try {
    const first = await downloadMapCheckpoints({
      shard: 'both',
      outDir: tmpDir,
      baseUrl: hub.baseUrl,
      allowHttpLoopback: true,
      env: { HF_TOKEN: 'hf_test_secret_token' },
      log: () => {},
    });
    assert.equal(first.length, 2);
    assert.equal(first[0].status, 'downloaded');
    assert.equal(first[1].status, 'downloaded');
    assert.equal(downloadHits, 2);
    assert.equal(configHeadHits, 1, 'downloading both shards must send exactly one HEAD config.json');
    assert.ok(hubAuthHeaders.every(h => h === 'Bearer hf_test_secret_token'));
    assert.deepEqual(cdnAuthHeaders, [null, null, null]);

    const surfacePath = path.join(tmpDir, 'surface_unet_v3.pt');
    const cavesPath = path.join(tmpDir, 'caves_unet_v3.pt');
    assert.equal((await sha256File(surfacePath)).sha256, manifest.files.surface.sha256);
    assert.equal((await sha256File(cavesPath)).sha256, manifest.files.caves.sha256);
    assert.deepEqual(fs.readdirSync(tmpDir).sort(), ['caves_unet_v3.pt', 'surface_unet_v3.pt']);

    // Second run without --force skips re-downloading already verified checkpoints (and does not ping config.json)
    const second = await downloadMapCheckpoints({
      shard: 'both',
      outDir: tmpDir,
      baseUrl: hub.baseUrl,
      allowHttpLoopback: true,
      env: {},
      log: () => {},
    });
    assert.equal(second[0].status, 'up_to_date');
    assert.equal(second[1].status, 'up_to_date');
    assert.equal(downloadHits, 2);
    assert.equal(configHeadHits, 1, 'up_to_date skip must not inflate download tracking');

    // Existing differing file (size mismatch) MUST be preserved unless --force is supplied (F-001)
    const customSizeModel = Buffer.from('LOCALLY_TRAINED_MODEL_DIFFERENT_SIZE');
    fs.writeFileSync(surfacePath, customSizeModel);
    await assert.rejects(
      () => downloadMapCheckpoints({
        shard: 'surface',
        outDir: tmpDir,
        baseUrl: hub.baseUrl,
        allowHttpLoopback: true,
        env: {},
        log: () => {},
      }),
      /Refusing to overwrite.*size mismatch.*--force/,
    );
    assert.deepEqual(fs.readFileSync(surfacePath), customSizeModel);
    assert.equal(downloadHits, 2);

    // Existing differing file (same size, different digest) MUST also be preserved unless --force (F-001)
    const customSameSizeModel = Buffer.from('LOCALLY_TRAINED_SAME_LENGTH_V99999');
    assert.equal(customSameSizeModel.length, surfaceBytes.length);
    fs.writeFileSync(surfacePath, customSameSizeModel);
    await assert.rejects(
      () => downloadMapCheckpoints({
        shard: 'surface',
        outDir: tmpDir,
        baseUrl: hub.baseUrl,
        allowHttpLoopback: true,
        env: {},
        log: () => {},
      }),
      /Refusing to overwrite.*digest mismatch.*--force/,
    );
    assert.deepEqual(fs.readFileSync(surfacePath), customSameSizeModel);
    assert.equal(downloadHits, 2);

    // Explicit --force replaces the differing checkpoint atomically
    const forced = await downloadMapCheckpoints({
      shard: 'surface',
      outDir: tmpDir,
      baseUrl: hub.baseUrl,
      allowHttpLoopback: true,
      force: true,
      env: {},
      log: () => {},
    });
    assert.equal(forced[0].status, 'downloaded');
    assert.equal(downloadHits, 3);
    assert.equal((await sha256File(surfacePath)).sha256, manifest.files.surface.sha256);

    // Whitespace-only HF_TOKEN falls back to valid HUGGING_FACE_HUB_TOKEN (F-008)
    hubAuthHeaders.length = 0;
    cdnAuthHeaders.length = 0;
    const fallbackAuth = await downloadMapCheckpoints({
      shard: 'surface',
      outDir: tmpDir,
      baseUrl: hub.baseUrl,
      allowHttpLoopback: true,
      force: true,
      env: { HF_TOKEN: '   ', HUGGING_FACE_HUB_TOKEN: 'hf_alt_fallback_token' },
      log: () => {},
    });
    assert.equal(fallbackAuth[0].status, 'downloaded');
    assert.ok(hubAuthHeaders.length > 0 && hubAuthHeaders.every(h => h === 'Bearer hf_alt_fallback_token'));
    assert.deepEqual(cdnAuthHeaders, [null, null]);
    assert.equal(downloadHits, 4);
    assert.equal(configHeadHits, 3);

    // Concurrent destination creation during fetch MUST NOT be clobbered without --force (F-009)
    const concurrentDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dst-map-dl-race-'));
    try {
      const raceDest = path.join(concurrentDir, 'surface_unet_v3.pt');
      const localTrainedBytes = Buffer.from('CONCURRENTLY_TRAINED_CHECKPOINT_DO_NOT_OVERWRITE');
      await assert.rejects(
        () => downloadMapCheckpoints({
          shard: 'surface',
          outDir: concurrentDir,
          baseUrl: hub.baseUrl,
          allowHttpLoopback: true,
          fetchImpl: async (url, init) => {
            if (url.includes('surface')) {
              fs.writeFileSync(raceDest, localTrainedBytes);
            }
            return fetch(url, init);
          },
          env: {},
          log: () => {},
        }),
        /Refusing to overwrite.*created during download.*--force/,
      );
      assert.deepEqual(fs.readFileSync(raceDest), localTrainedBytes);
      assert.deepEqual(fs.readdirSync(concurrentDir), ['surface_unet_v3.pt']);

      // Concurrent creation of an IDENTICAL verified file resolves cleanly as up_to_date without leaving temp files
      const sameDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dst-map-dl-race-same-'));
      try {
        const sameDest = path.join(sameDir, 'surface_unet_v3.pt');
        const raceSame = await downloadMapCheckpoints({
          shard: 'surface',
          outDir: sameDir,
          baseUrl: hub.baseUrl,
          allowHttpLoopback: true,
          fetchImpl: async (url, init) => {
            if (url.includes('surface') && !fs.existsSync(sameDest)) {
              fs.writeFileSync(sameDest, surfaceBytes);
            }
            return fetch(url, init);
          },
          env: {},
          log: () => {},
        });
        assert.equal(raceSame[0].status, 'up_to_date');
        assert.deepEqual(fs.readFileSync(sameDest), surfaceBytes);
        assert.deepEqual(fs.readdirSync(sameDir), ['surface_unet_v3.pt']);
      } finally {
        fs.rmSync(sameDir, { recursive: true, force: true });
      }
    } finally {
      fs.rmSync(concurrentDir, { recursive: true, force: true });
    }
  } finally {
    await hub.close();
    await cdn.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('downloadMapCheckpoints uses pinned Hugging Face metadata directly on default release without fetching manifest', async () => {
  // 0. Independent literal regression check on shipped map-unet-v3 pins (F-001)
  assert.deepEqual(PINNED_MAP_UNET_RELEASE, {
    repo: '0xflicker/dst-mcp-models',
    revision: 'map-unet-v3',
    trackingRevision: 'map-unet-v3',
    taxonomyHash: 'f45853067b132027',
    files: {
      surface: {
        remotePath: 'map_unet/surface_unet_v3.pt',
        filename: 'surface_unet_v3.pt',
        sha256: '65246a7be87653c4c664299b96c3add85577f86acdfee874aeb52f683f9d433d',
        bytes: 39087121,
      },
      caves: {
        remotePath: 'map_unet/caves_unet_v3.pt',
        filename: 'caves_unet_v3.pt',
        sha256: 'bb74be580d6b1d4770d70dd59f039dcc15ec9d06032b05513bc0000af8df5c2d',
        bytes: 39067715,
      },
    },
  });

  const seenUrls = [];
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dst-map-dl-pinned-'));
  try {
    // 1. Default release hits pinned checkpoint URL directly (never requests manifest.json)
    //    and rejects wrong Content-Length against pinned byte size (F-005).
    await assert.rejects(
      () => downloadMapCheckpoints({
        shard: 'surface',
        outDir: tmpDir,
        fetchImpl: async url => {
          seenUrls.push(url);
          return new Response(new Uint8Array(16), {
            status: 200,
            headers: { 'content-length': '16' },
          });
        },
        env: {},
        log: () => {},
      }),
      new RegExp(`Size mismatch.*expected ${PINNED_MAP_UNET_RELEASE.files.surface.bytes}`),
    );
    assert.deepEqual(seenUrls, [
      'https://huggingface.co/0xflicker/dst-mcp-models/resolve/map-unet-v3/map_unet/surface_unet_v3.pt',
    ]);

    // 2. Exact pinned byte size with wrong content fails against pinned SHA-256 without manifest fetch
    seenUrls.length = 0;
    const expectedBytes = PINNED_MAP_UNET_RELEASE.files.caves.bytes;
    const chunk = Buffer.alloc(1024 * 1024);
    await assert.rejects(
      () => downloadMapCheckpoints({
        shard: 'caves',
        outDir: tmpDir,
        fetchImpl: async url => {
          seenUrls.push(url);
          let remaining = expectedBytes;
          const body = new ReadableStream({
            pull(controller) {
              if (remaining <= 0) {
                controller.close();
                return;
              }
              const n = Math.min(remaining, chunk.byteLength);
              remaining -= n;
              controller.enqueue(n === chunk.byteLength ? chunk : chunk.subarray(0, n));
            },
          });
          return new Response(body, {
            status: 200,
            headers: { 'content-length': String(expectedBytes) },
          });
        },
        env: {},
        log: () => {},
      }),
      new RegExp(`SHA-256 mismatch.*expected ${PINNED_MAP_UNET_RELEASE.files.caves.sha256}`),
    );
    assert.deepEqual(seenUrls, [
      'https://huggingface.co/0xflicker/dst-mcp-models/resolve/map-unet-v3/map_unet/caves_unet_v3.pt',
    ]);
    assert.deepEqual(fs.readdirSync(tmpDir), []);

    // 3. Successful pinned download uses production PINNED_MAP_UNET_RELEASE metadata (including trackingRevision)
    //    to ping HEAD .../resolve/map-unet-v3/config.json once for both shards, skips tracking on up_to_date runs,
    //    tracks mixed cached+downloaded runs, and treats both HTTP 404 and transport failures as non-fatal (F-002, F-003).
    const miniSurface = Buffer.from('PINNED_MINI_SURFACE_V3');
    const miniCaves = Buffer.from('PINNED_MINI_CAVES_V3');
    const miniPinned = {
      ...PINNED_MAP_UNET_RELEASE,
      files: {
        surface: {
          remotePath: 'map_unet/surface_unet_v3.pt',
          filename: 'surface_unet_v3.pt',
          sha256: sha256Buf(miniSurface),
          bytes: miniSurface.length,
        },
        caves: {
          remotePath: 'map_unet/caves_unet_v3.pt',
          filename: 'caves_unet_v3.pt',
          sha256: sha256Buf(miniCaves),
          bytes: miniCaves.length,
        },
      },
    };

    const requests = [];
    const okRun = await downloadMapCheckpoints({
      shard: 'both',
      outDir: tmpDir,
      pinnedRelease: miniPinned,
      fetchImpl: async (url, init) => {
        requests.push({ method: init?.method, url });
        if (url.endsWith('/surface_unet_v3.pt')) {
          return new Response(miniSurface, { status: 200, headers: { 'content-length': String(miniSurface.length) } });
        }
        if (url.endsWith('/caves_unet_v3.pt')) {
          return new Response(miniCaves, { status: 200, headers: { 'content-length': String(miniCaves.length) } });
        }
        if (url.endsWith('/resolve/map-unet-v3/config.json') && init?.method === 'HEAD') {
          return new Response(null, { status: 200 });
        }
        return new Response(null, { status: 404 });
      },
      env: {},
      log: () => {},
    });
    assert.deepEqual(okRun.map(r => r.status), ['downloaded', 'downloaded']);
    assert.deepEqual(requests, [
      { method: 'GET', url: 'https://huggingface.co/0xflicker/dst-mcp-models/resolve/map-unet-v3/map_unet/surface_unet_v3.pt' },
      { method: 'GET', url: 'https://huggingface.co/0xflicker/dst-mcp-models/resolve/map-unet-v3/map_unet/caves_unet_v3.pt' },
      { method: 'HEAD', url: 'https://huggingface.co/0xflicker/dst-mcp-models/resolve/map-unet-v3/config.json' },
    ]);

    // Up-to-date pinned re-run makes zero network requests
    requests.length = 0;
    const cachedRun = await downloadMapCheckpoints({
      shard: 'both',
      outDir: tmpDir,
      pinnedRelease: miniPinned,
      fetchImpl: async (url, init) => {
        requests.push({ method: init?.method, url });
        return new Response(null, { status: 500 });
      },
      env: {},
      log: () => {},
    });
    assert.deepEqual(cachedRun.map(r => r.status), ['up_to_date', 'up_to_date']);
    assert.deepEqual(requests, []);

    // Mixed cached (surface up_to_date) + downloaded (caves missing) still triggers HEAD config.json once
    // and succeeds even when HEAD returns HTTP 404 (F-003)
    fs.unlinkSync(path.join(tmpDir, 'caves_unet_v3.pt'));
    requests.length = 0;
    const mixed404Run = await downloadMapCheckpoints({
      shard: 'both',
      outDir: tmpDir,
      pinnedRelease: miniPinned,
      fetchImpl: async (url, init) => {
        requests.push({ method: init?.method, url });
        if (url.endsWith('/caves_unet_v3.pt')) {
          return new Response(miniCaves, { status: 200, headers: { 'content-length': String(miniCaves.length) } });
        }
        if (url.endsWith('/resolve/map-unet-v3/config.json') && init?.method === 'HEAD') {
          return new Response('not found', { status: 404 });
        }
        return new Response(null, { status: 500 });
      },
      env: {},
      log: () => {},
    });
    assert.deepEqual(mixed404Run.map(r => r.status), ['up_to_date', 'downloaded']);
    assert.deepEqual(requests, [
      { method: 'GET', url: 'https://huggingface.co/0xflicker/dst-mcp-models/resolve/map-unet-v3/map_unet/caves_unet_v3.pt' },
      { method: 'HEAD', url: 'https://huggingface.co/0xflicker/dst-mcp-models/resolve/map-unet-v3/config.json' },
    ]);

    // Transport exception on HEAD config.json is strictly non-fatal after checkpoints succeed
    requests.length = 0;
    const trackingFailsRun = await downloadMapCheckpoints({
      shard: 'surface',
      outDir: tmpDir,
      force: true,
      pinnedRelease: miniPinned,
      fetchImpl: async (url, init) => {
        requests.push({ method: init?.method, url });
        if (url.endsWith('/surface_unet_v3.pt')) {
          return new Response(miniSurface, { status: 200, headers: { 'content-length': String(miniSurface.length) } });
        }
        throw new TypeError('simulated tracking network failure');
      },
      env: {},
      log: () => {},
    });
    assert.equal(trackingFailsRun[0].status, 'downloaded');
    assert.deepEqual(requests, [
      { method: 'GET', url: 'https://huggingface.co/0xflicker/dst-mcp-models/resolve/map-unet-v3/map_unet/surface_unet_v3.pt' },
      { method: 'HEAD', url: 'https://huggingface.co/0xflicker/dst-mcp-models/resolve/map-unet-v3/config.json' },
    ]);

    // 4. Tracking redirect chain enforces a single total deadline rather than resetting per hop (F-001)
    let slowHops = 0;
    const t0 = performance.now();
    const slowTracked = await recordHubDownload({
      repo: DEFAULT_HF_REPO,
      revision: 'main',
      timeoutMs: 120,
      fetchImpl: async (_url, init) => {
        slowHops += 1;
        await new Promise((resolve, reject) => {
          const timer = setTimeout(resolve, 65);
          init?.signal?.addEventListener('abort', () => {
            clearTimeout(timer);
            reject(init.signal.reason || new Error('aborted'));
          }, { once: true });
        });
        if (slowHops >= 4) {
          return new Response(null, { status: 200 });
        }
        return new Response(null, {
          status: 302,
          headers: { location: `https://huggingface.co/hop/${slowHops}` },
        });
      },
    });
    const elapsedMs = performance.now() - t0;
    assert.equal(slowTracked, false, 'redirect chain exceeding total tracking deadline must abort');
    assert.ok(slowHops <= 3, `expected <=3 hops before 120ms deadline, got ${slowHops}`);
    assert.ok(elapsedMs < 350, `expected bounded total tracking time, got ${elapsedMs.toFixed(1)}ms`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('downloadMapCheckpoints rejects SHA-256 mismatch, file/directory symlinks & junctions, and cleans up temp files', async () => {
  const goodBytes = Buffer.from('EXPECTED_BYTES_1234');
  const tamperedBytes = Buffer.from('TAMPERED_BYTES_1234');
  assert.equal(goodBytes.length, tamperedBytes.length);

  const manifest = {
    schema_version: 1,
    files: {
      surface: {
        remote_path: 'map_unet/surface_unet.pt',
        filename: 'surface_unet.pt',
        sha256: sha256Buf(goodBytes),
        bytes: goodBytes.length,
      },
    },
  };

  const hub = await startServer((req, res) => {
    if (req.url.endsWith('manifest.json')) {
      const body = Buffer.from(JSON.stringify(manifest));
      res.writeHead(200, { 'Content-Type': 'application/json', 'Content-Length': String(body.length) });
      res.end(body);
      return;
    }
    res.writeHead(200, { 'Content-Length': String(tamperedBytes.length) });
    res.end(tamperedBytes);
  });

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dst-map-dl-bad-'));
  try {
    // 1. Tampered payload fails SHA-256 verification and leaves no partial/temp files
    await assert.rejects(
      () => downloadMapCheckpoints({
        shard: 'surface',
        outDir: tmpDir,
        baseUrl: hub.baseUrl,
        allowHttpLoopback: true,
        env: {},
        log: () => {},
      }),
      /SHA-256 mismatch/,
    );
    assert.deepEqual(fs.readdirSync(tmpDir), []);

    // 2. Output-directory symlink (POSIX) or junction (Windows) is rejected on both outDir and ancestors (F-004)
    const outsideDir = path.join(tmpDir, 'outside');
    fs.mkdirSync(outsideDir);
    const linkedDir = path.join(tmpDir, 'linked_dir');
    fs.symlinkSync(outsideDir, linkedDir, process.platform === 'win32' ? 'junction' : 'dir');
    await assert.rejects(
      () => downloadMapCheckpoints({
        shard: 'surface',
        outDir: linkedDir,
        baseUrl: hub.baseUrl,
        allowHttpLoopback: true,
        env: {},
        log: () => {},
      }),
      /symbolic link or junction/,
    );
    await assert.rejects(
      () => downloadMapCheckpoints({
        shard: 'surface',
        outDir: path.join(linkedDir, 'nested'),
        baseUrl: hub.baseUrl,
        allowHttpLoopback: true,
        env: {},
        log: () => {},
      }),
      /symbolic link or junction/,
    );
    // Even if the OS temp-root env var (TEMP on Windows, TMPDIR on POSIX) points to a symlink/junction,
    // assertSafeOutputDir still inspects from filesystem root (F-004, F-010)
    const tmpVar = process.platform === 'win32' ? 'TEMP' : 'TMPDIR';
    const prevTmp = process.env[tmpVar];
    try {
      process.env[tmpVar] = linkedDir;
      assert.equal(path.resolve(os.tmpdir()), path.resolve(linkedDir));
      await assert.rejects(
        () => assertSafeOutputDir(path.join(linkedDir, 'nested')),
        /symbolic link or junction/,
      );
    } finally {
      if (prevTmp === undefined) delete process.env[tmpVar];
      else process.env[tmpVar] = prevTmp;
    }
    assert.deepEqual(fs.readdirSync(outsideDir), []);

    // 3. Existing symlink at final target filename is rejected without following it
    if (process.platform !== 'win32') {
      const victim = path.join(tmpDir, 'victim.txt');
      fs.writeFileSync(victim, 'DO_NOT_TOUCH');
      fs.symlinkSync(victim, path.join(tmpDir, 'surface_unet.pt'));
      await assert.rejects(
        () => downloadMapCheckpoints({
          shard: 'surface',
          outDir: tmpDir,
          baseUrl: hub.baseUrl,
          allowHttpLoopback: true,
          env: {},
          log: () => {},
        }),
        /symbolic link/,
      );
      assert.equal(fs.readFileSync(victim, 'utf8'), 'DO_NOT_TOUCH');
    }
  } finally {
    await hub.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('downloadMapCheckpoints redacts credentials & signed URLs on all error paths, enforces redirect limits, and aborts stalled streams', async () => {
  const payload = Buffer.from('VALID_16_BYTE_OK');
  const manifest = {
    schema_version: 1,
    files: {
      surface: {
        remote_path: 'map_unet/surface_unet.pt',
        filename: 'surface_unet.pt',
        sha256: sha256Buf(payload),
        bytes: payload.length,
      },
    },
  };

  let mode = 'loop';
  const hub = await startServer((req, res) => {
    const pathname = new URL(req.url, 'http://127.0.0.1').pathname;
    if (pathname.endsWith('manifest.json')) {
      const body = Buffer.from(JSON.stringify(manifest));
      res.writeHead(200, { 'Content-Type': 'application/json', 'Content-Length': String(body.length) });
      res.end(body);
      return;
    }
    if (mode === 'loop') {
      res.writeHead(302, { Location: '/loop' });
      res.end();
      return;
    }
    if (mode === 'signed-403') {
      if (pathname.includes('/resolve/')) {
        res.writeHead(302, { Location: '/signed-fail?Signature=TOP_SECRET_SIG' });
        res.end();
        return;
      }
      res.writeHead(403);
      res.end();
      return;
    }
    if (mode === 'userinfo-redirect') {
      res.writeHead(302, { Location: 'https://secretuser:secretpass@cdn.hf.co/obj?Signature=SIGNED_QUERY' });
      res.end();
      return;
    }
    if (mode === 'stall') {
      res.writeHead(200, { 'Content-Length': String(payload.length) });
      res.write(payload.subarray(0, 4));
      return;
    }
    res.writeHead(404);
    res.end();
  });

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dst-map-dl-edge-'));
  try {
    // 1. Invalid bearer token with newline MUST be rejected without echoing the token (F-002)
    await assert.rejects(
      () => downloadMapCheckpoints({
        shard: 'surface',
        outDir: tmpDir,
        baseUrl: hub.baseUrl,
        allowHttpLoopback: true,
        env: { HF_TOKEN: 'hf_SUPER_SECRET_TOKEN\r\nX-Injected: 1' },
        log: () => {},
      }),
      err => {
        assert.match(err.message, /Invalid HF_TOKEN/);
        assert.ok(!err.message.includes('hf_SUPER_SECRET_TOKEN'), 'must never leak token in error');
        return true;
      },
    );

    // 2. Redirect containing URL userinfo + signed query fails with constant error (F-002)
    mode = 'userinfo-redirect';
    await assert.rejects(
      () => downloadMapCheckpoints({
        shard: 'surface',
        outDir: tmpDir,
        baseUrl: hub.baseUrl,
        allowHttpLoopback: true,
        env: {},
        log: () => {},
      }),
      err => {
        assert.match(err.message, /embedded credentials/);
        assert.ok(!err.message.includes('secretuser'));
        assert.ok(!err.message.includes('secretpass'));
        assert.ok(!err.message.includes('SIGNED_QUERY'));
        return true;
      },
    );

    // 3. Raw fetch transport error containing signed query string MUST be sanitized (F-002)
    await assert.rejects(
      () => downloadMapCheckpoints({
        shard: 'surface',
        outDir: tmpDir,
        fetchImpl: async url => {
          if (url.includes('huggingface.co')) {
            return new Response(null, {
              status: 302,
              headers: { location: 'https://us.aws.cdn.hf.co/blob/abc?Signature=RAW_FETCH_SECRET' },
            });
          }
          const e = new TypeError(`fetch failed for ${url}`);
          e.cause = { code: 'ECONNRESET' };
          throw e;
        },
        env: {},
        log: () => {},
      }),
      err => {
        assert.match(err.message, /Network error \(ECONNRESET\)/);
        assert.ok(!err.message.includes('RAW_FETCH_SECRET'), 'must sanitize raw transport errors');
        return true;
      },
    );

    // 4. Redirect loop limit
    mode = 'loop';
    await assert.rejects(
      () => downloadMapCheckpoints({
        shard: 'surface',
        outDir: tmpDir,
        baseUrl: hub.baseUrl,
        allowHttpLoopback: true,
        env: {},
        log: () => {},
      }),
      /Too many redirects/,
    );

    // 5. HTTP 403 on signed URL redacts query string
    mode = 'signed-403';
    await assert.rejects(
      () => downloadMapCheckpoints({
        shard: 'surface',
        outDir: tmpDir,
        baseUrl: hub.baseUrl,
        allowHttpLoopback: true,
        env: {},
        log: () => {},
      }),
      err => {
        assert.match(err.message, /HTTP 403/);
        assert.ok(!err.message.includes('TOP_SECRET_SIG'), 'must strip signed query string from errors');
        return true;
      },
    );

    // 6. Stalled body stream aborts cleanly via idle timeout and cleans up temp file
    mode = 'stall';
    await assert.rejects(
      () => downloadMapCheckpoints({
        shard: 'surface',
        outDir: tmpDir,
        baseUrl: hub.baseUrl,
        allowHttpLoopback: true,
        timeoutMs: 150,
        env: {},
        log: () => {},
      }),
      /stalled/,
    );
    assert.deepEqual(fs.readdirSync(tmpDir), []);
  } finally {
    await hub.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
