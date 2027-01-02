import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {
  DEFAULT_RL_HF_REVISION,
  downloadRlCheckpoints,
  parseRlDownloadArgs,
} from '../scripts/rl-download.mjs';
import { UsageError, sha256File } from '../scripts/map-download.mjs';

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

test('parseRlDownloadArgs validates flags and rejects invalid specialists', () => {
  const def = parseRlDownloadArgs([], {});
  assert.equal(def.specialist, 'all');
  assert.equal(def.revision, DEFAULT_RL_HF_REVISION);
  assert.equal(def.force, false);

  const ag = parseRlDownloadArgs(['--specialist', 'ag', '--force'], {});
  assert.equal(ag.specialist, 'ag');
  assert.equal(ag.force, true);

  assert.throws(() => parseRlDownloadArgs(['--specialist', 'ocean'], {}), UsageError);
  assert.throws(() => parseRlDownloadArgs(['--bogus'], {}), UsageError);
});

test('downloadRlCheckpoints fetches verified Overworld, Caves, and AG checkpoints atomically', async () => {
  const payloads = {
    overworld: Buffer.from('FAKE_OW_NATIVE_V1_2_CHECKPOINT'),
    caves: Buffer.from('FAKE_CV_NATIVE_V1_2_CHECKPOINT'),
    ag: Buffer.from('FAKE_AG_NATIVE_V1_2_CHECKPOINT'),
  };
  const manifest = {
    schema_version: 1,
    files: Object.fromEntries(Object.entries(payloads).map(([k, buf]) => [k, {
      remote_path: `native_rl/${k}.pt`,
      filename: `${k}.pt`,
      sha256: sha256Buf(buf),
      bytes: buf.length,
    }])),
  };
  let headHits = 0;
  const hub = await startServer((req, res) => {
    if (req.url === `/0xflicker/dst-mcp-models/resolve/${DEFAULT_RL_HF_REVISION}/native_rl/manifest.json`) {
      const body = Buffer.from(JSON.stringify(manifest));
      res.writeHead(200, { 'Content-Type': 'application/json', 'Content-Length': String(body.length) });
      res.end(body);
      return;
    }
    for (const [k, buf] of Object.entries(payloads)) {
      if (req.url === `/0xflicker/dst-mcp-models/resolve/${DEFAULT_RL_HF_REVISION}/native_rl/${k}.pt`) {
        res.writeHead(200, { 'Content-Length': String(buf.length) });
        res.end(buf);
        return;
      }
    }
    if (req.method === 'HEAD' && req.url === `/0xflicker/dst-mcp-models/resolve/${DEFAULT_RL_HF_REVISION}/config.json`) {
      headHits += 1;
      res.writeHead(200);
      res.end();
      return;
    }
    res.writeHead(404);
    res.end();
  });

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dst-rl-dl-'));
  try {
    const first = await downloadRlCheckpoints({
      specialist: 'all',
      outDir: tmpDir,
      baseUrl: hub.baseUrl,
      allowHttpLoopback: true,
      env: {},
      log: () => {},
    });
    assert.deepEqual(first.map(r => [r.specialist, r.status]), [
      ['overworld', 'downloaded'],
      ['caves', 'downloaded'],
      ['ag', 'downloaded'],
    ]);
    assert.equal(headHits, 1);
    for (const [k, buf] of Object.entries(payloads)) {
      const verified = await sha256File(path.join(tmpDir, `${k}.pt`));
      assert.equal(verified.sha256, sha256Buf(buf));
    }

    const second = await downloadRlCheckpoints({
      specialist: 'all',
      outDir: tmpDir,
      baseUrl: hub.baseUrl,
      allowHttpLoopback: true,
      env: {},
      log: () => {},
    });
    assert.deepEqual(second.map(r => r.status), ['up_to_date', 'up_to_date', 'up_to_date']);
    assert.equal(headHits, 1);
  } finally {
    await hub.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('downloadRlCheckpoints enforces per-chunk timeout when manifest body stalls after headers', async () => {
  const hub = await startServer((req, res) => {
    if (req.url === `/0xflicker/dst-mcp-models/resolve/${DEFAULT_RL_HF_REVISION}/native_rl/manifest.json`) {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.write('{"schema_version":1,"files":{');
      // Intentionally stall without calling res.end()!
      return;
    }
    res.writeHead(404);
    res.end();
  });

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dst-rl-stall-'));
  try {
    await assert.rejects(
      () => downloadRlCheckpoints({
        specialist: 'overworld',
        outDir: tmpDir,
        baseUrl: hub.baseUrl,
        allowHttpLoopback: true,
        timeoutMs: 120,
        env: {},
        log: () => {},
      }),
      /stalled/i,
    );
  } finally {
    await hub.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
