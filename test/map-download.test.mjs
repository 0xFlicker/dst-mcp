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
  buildResolveUrl,
  downloadMapCheckpoints,
  parseDownloadArgs,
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

test('parseDownloadArgs validates flags, defaults, and rejects unsafe repo/revision values', () => {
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

  assert.throws(() => parseDownloadArgs(['--shard', 'ocean'], {}), UsageError);
  assert.throws(() => parseDownloadArgs(['--repo', '../evil'], {}), UsageError);
  assert.throws(() => parseDownloadArgs(['--repo', 'a/b/c'], {}), UsageError);
  assert.throws(() => parseDownloadArgs(['--revision', '../main'], {}), UsageError);
  assert.throws(() => parseDownloadArgs(['--out-dir'], {}), UsageError);
  assert.throws(() => parseDownloadArgs(['--out-dir', '--force'], {}), UsageError);
  assert.throws(() => parseDownloadArgs(['--bogus'], {}), UsageError);

  const url = buildResolveUrl(DEFAULT_HF_BASE_URL, '0xflicker/dst-mcp-models', 'map-unet-v1', 'map_unet/surface_unet.pt');
  assert.equal(
    url.toString(),
    'https://huggingface.co/0xflicker/dst-mcp-models/resolve/map-unet-v1/map_unet/surface_unet.pt',
  );
  assert.throws(
    () => buildResolveUrl('http://huggingface.co', '0xflicker/dst-mcp-models', 'map-unet-v1', 'map_unet/surface_unet.pt'),
    /disallowed URL scheme/,
  );
  assert.equal(PINNED_MAP_UNET_RELEASE.files.surface.sha256.length, 64);
  assert.equal(PINNED_MAP_UNET_RELEASE.files.caves.sha256.length, 64);
});

test('downloadMapCheckpoints verifies SHA-256 across relative + cross-origin redirects, strips auth off-origin, and skips verified cache', async () => {
  const surfaceBytes = Buffer.from('FAKE_SURFACE_CHECKPOINT_PAYLOAD_V1');
  const cavesBytes = Buffer.from('FAKE_CAVES_CHECKPOINT_PAYLOAD_V1');
  const manifest = {
    schema_version: 1,
    files: {
      surface: {
        remote_path: 'map_unet/surface_unet.pt',
        filename: 'surface_unet.pt',
        sha256: sha256Buf(surfaceBytes),
        bytes: surfaceBytes.length,
      },
      caves: {
        remote_path: 'map_unet/caves_unet.pt',
        filename: 'caves_unet.pt',
        sha256: sha256Buf(cavesBytes),
        bytes: cavesBytes.length,
      },
    },
  };

  const cdnAuthHeaders = [];
  const hubAuthHeaders = [];
  let downloadHits = 0;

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
    res.writeHead(404);
    res.end();
  });

  const hub = await startServer((req, res) => {
    hubAuthHeaders.push(req.headers.authorization ?? null);
    if (req.url === '/0xflicker/dst-mcp-models/resolve/map-unet-v1/map_unet/manifest.json') {
      // Relative redirect like Hugging Face /api/resolve-cache/...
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
    if (req.url === '/0xflicker/dst-mcp-models/resolve/map-unet-v1/map_unet/surface_unet.pt') {
      // Cross-origin redirect to CDN server (different port => different origin)
      res.writeHead(302, { Location: `${cdn.baseUrl}/cdn/surface.pt?sig=redacted` });
      res.end();
      return;
    }
    if (req.url === '/0xflicker/dst-mcp-models/resolve/map-unet-v1/map_unet/caves_unet.pt') {
      res.writeHead(302, { Location: `${cdn.baseUrl}/cdn/caves.pt?sig=redacted` });
      res.end();
      return;
    }
    res.writeHead(404);
    res.end();
  });

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dst-map-dl-'));
  try {
    const logs = [];
    const first = await downloadMapCheckpoints({
      shard: 'both',
      outDir: tmpDir,
      baseUrl: hub.baseUrl,
      allowHttpLoopback: true,
      env: { HF_TOKEN: 'hf_test_secret_token' },
      log: msg => logs.push(msg),
    });
    assert.equal(first.length, 2);
    assert.equal(first[0].status, 'downloaded');
    assert.equal(first[1].status, 'downloaded');
    assert.equal(downloadHits, 2);
    // Auth header MUST be sent to hub origin and STRIPPED on cross-origin CDN redirect
    assert.ok(hubAuthHeaders.every(h => h === 'Bearer hf_test_secret_token'));
    assert.deepEqual(cdnAuthHeaders, [null, null]);

    // Verify downloaded files match exact contents and no temp files remain
    const surfaceOnDisk = await sha256File(path.join(tmpDir, 'surface_unet.pt'));
    const cavesOnDisk = await sha256File(path.join(tmpDir, 'caves_unet.pt'));
    assert.equal(surfaceOnDisk.sha256, manifest.files.surface.sha256);
    assert.equal(cavesOnDisk.sha256, manifest.files.caves.sha256);
    assert.deepEqual(fs.readdirSync(tmpDir).sort(), ['caves_unet.pt', 'surface_unet.pt']);

    // Second run without --force skips re-downloading already verified checkpoints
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

    // --force re-downloads and atomically replaces existing file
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
  } finally {
    await hub.close();
    await cdn.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('downloadMapCheckpoints rejects SHA-256 mismatch, symlink targets, and cleans up temp files', async () => {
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

    // 2. Existing symlink at target destination is rejected without following it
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
    await fs.promises.rm(tmpDir, { recursive: true, force: true });
  }
});

test('downloadMapCheckpoints enforces redirect limits, redacts query strings on errors, and aborts stalled streams', async () => {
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
    if (mode === 'stall') {
      res.writeHead(200, { 'Content-Length': String(payload.length) });
      res.write(payload.subarray(0, 4));
      // Leave socket open without ending to trigger idle timeout
      return;
    }
    res.writeHead(404);
    res.end();
  });

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dst-map-dl-edge-'));
  try {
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
