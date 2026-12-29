import { createInterface } from 'node:readline';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';

export function parseRecordArgs(argv = process.argv.slice(2), { env = process.env, isTTY = process.stdin.isTTY } = {}) {
  const { values } = parseArgs({
    args: argv,
    options: {
      source: { type: 'string' },
      'run-id': { type: 'string' },
      hz: { type: 'string' },
      schema: { type: 'string' },
      url: { type: 'string' },
      'non-interactive': { type: 'boolean', default: false },
      help: { type: 'boolean', default: false },
    },
  });
  if (values.help) return { help: true };
  const rawSource = values.source ?? env?.DST_RECORD_SOURCE ?? (values['non-interactive'] ? 'bot' : (isTTY ? 'human' : 'bot'));
  if (rawSource !== 'human' && rawSource !== 'bot') {
    throw new Error(`Invalid --source ${JSON.stringify(rawSource)}; use "bot" or "human".`);
  }
  const schema = values.schema ?? 'expedition';
  if (!['expedition', 'combat', 'arena'].includes(schema)) {
    throw new Error(`Invalid --schema ${JSON.stringify(schema)}; use "expedition", "combat", or "arena".`);
  }
  const hz = values.hz === undefined ? 20 : Number(values.hz);
  if (!Number.isInteger(hz) || hz < 5 || hz > 30) {
    throw new Error('Choose an integer --hz between 5 and 30.');
  }
  const runId = values['run-id'];
  if (runId !== undefined && !/^[A-Za-z0-9._-]{1,80}$/.test(runId)) {
    throw new Error('Invalid --run-id; use 1–80 letters, digits, dots, underscores, or dashes.');
  }
  const url = values.url ?? 'http://127.0.0.1:8766';
  const parsedUrl = new URL(url);
  if (!['127.0.0.1', 'localhost'].includes(parsedUrl.hostname)) {
    throw new Error('Expedition recorder only connects to the local loopback bridge.');
  }
  return {
    help: false,
    source: rawSource,
    schema,
    hz,
    run_id: runId,
    url: url.replace(/\/$/, ''),
    nonInteractive: Boolean(values['non-interactive']),
  };
}

async function main() {
  const options = parseRecordArgs();
  if (options.help) {
    console.log(`node scripts/record-expedition.mjs [--source bot|human] [--run-id ID] [--hz 20]
    [--schema expedition|combat|arena] [--non-interactive] [--url http://127.0.0.1:8766]

Defaults to --source human in an interactive terminal and --source bot when
--non-interactive or redirected stdin is used (override with DST_RECORD_SOURCE).`);
    return;
  }
  const { url, source, schema, hz, run_id: runId, nonInteractive } = options;
  const client = new Client({ name: 'record-expedition', version: '1' });
  async function call(name, args) {
    const result = await client.callTool({ name, arguments: args });
    if (result.isError) throw Error(result.structuredContent?.error ?? result.content[0].text);
    return result.structuredContent;
  }
  const status = async () => (await fetch(url + '/demo/status', { signal: AbortSignal.timeout(3000) })).json();
  let run;
  let timer;
  let input;
  try {
    await client.connect(new StreamableHTTPClientTransport(new URL(url + '/mcp')));
    run = await call('dst_demo_record', {
      active: true, source, schema, hz, ...(runId ? { run_id: runId } : {}),
    });
    if (source === 'human') {
      console.log('Recording armed', run.run_id, '— play manually. Say “sync” and press Enter. Type stop when done.');
    } else {
      console.log('Bot expedition recording armed', run.run_id, `(schema=${schema}, hz=${hz}). Send SIGINT/SIGTERM or type stop to finalize.`);
    }
    const stopSignal = Promise.withResolvers();
    const onStop = () => {
      input?.close();
      stopSignal.resolve();
    };
    process.once('SIGINT', onStop);
    process.once('SIGTERM', onStop);
    timer = setInterval(async () => {
      try {
        const { active_stats: frames, expedition: e } = await status();
        if (frames?.run_id !== run.run_id) { onStop(); return; }
        const warning = e?.client_error || e?.error || frames.error;
        if (warning) console.error('Incomplete capture!', warning);
        const live = frames.last_at && Date.now() - Date.parse(frames.last_at) < 4000;
        console.log(live ? 'LIVE' : 'Waiting for frames', `[${source}]`, e?.shard ?? '', 'day', e?.day ?? '-',
          frames.frames, 'frames', frames.rpcs, 'inputs', e?.samples ?? '-', 'samples',
          e?.hz ?? '-', 'Hz', e?.gaps ?? '-', 'missing', e?.rollbacks ?? 0, 'possible rollbacks', 'map', e?.map ?? '-');
        if (e?.automated_frames) {
          if (source === 'human') console.warn('Combat control frames:', e.automated_frames);
          else console.log('Automated combat frames:', e.automated_frames);
        }
      } catch (error) { console.error('Cannot check recording:', error.message); }
    }, 5000);
    if (nonInteractive) {
      await stopSignal.promise;
    } else {
      input = createInterface({ input: process.stdin, output: process.stdout });
      input.on('SIGINT', onStop);
      for await (const line of input) {
        if (line.trim() === 'stop') break;
        if (schema === 'expedition') {
          console.log(await call('dst_expedition_mark', { label: line.trim() || 'sync' }));
        }
      }
    }
  } catch (error) {
    console.error('Expedition recorder:', error.message, 'Check that npm start is running.');
    process.exitCode = 1;
  } finally {
    clearInterval(timer);
    input?.close();
    try {
      if (run && (await status()).demo_record.run_id === run.run_id) {
        await call('dst_demo_record', { active: false });
        await new Promise(resolve => setTimeout(resolve, 1200));
        const { runs, expedition } = await status();
        const frames = runs.find(r => r.run_id === run.run_id);
        console.log('Stopped', run.run_id, frames?.frames ?? 0, 'frames in .local/human-demos/');
        console.log('Capture summary', expedition);
        if (!frames?.frames || (schema === 'expedition' && !expedition?.samples)
          || expedition?.error || expedition?.client_error || frames.error) {
          throw Error('Incomplete recording. Check /demo/status.');
        }
      }
    } finally { await client.close(); }
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await main();
}
