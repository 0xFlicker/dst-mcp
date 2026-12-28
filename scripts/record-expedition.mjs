import { createInterface } from 'node:readline';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';

const url = 'http://127.0.0.1:8766';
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
  run = await call('dst_demo_record', { active: true, source: 'human', schema: 'expedition', hz: 20 });
  console.log('Recording armed', run.run_id, '— play manually. Say “sync” and press Enter. Type stop when done.');
  input = createInterface({ input: process.stdin, output: process.stdout });
  input.on('SIGINT', () => input.close());
  timer = setInterval(async () => {
    try {
      const { active_stats: frames, expedition: e } = await status();
      if (frames?.run_id !== run.run_id) return input.close();
      const warning = e.client_error || e.error || frames.error;
      if (warning) console.error('Incomplete capture!', warning);
      const live = frames.last_at && Date.now() - Date.parse(frames.last_at) < 4000;
      console.log(live ? 'LIVE' : 'Waiting for frames', e.shard ?? '', 'day', e.day ?? '-',
        frames.frames, 'frames', frames.rpcs, 'inputs', e.samples, 'samples',
        e.hz ?? '-', 'Hz', e.gaps, 'missing', e.rollbacks, 'possible rollbacks', 'map', e.map ?? '-');
      if (e.automated_frames) console.warn('Combat control frames:', e.automated_frames);
    } catch (error) { console.error('Cannot check recording:', error.message); }
  }, 5000);
  for await (const line of input) {
    if (line.trim() === 'stop') break;
    console.log(await call('dst_expedition_mark', { label: line.trim() || 'sync' }));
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
      if (!frames?.frames || !expedition.samples || expedition.error || expedition.client_error || frames.error)
        throw Error('Incomplete recording. Check /demo/status.');
    }
  } finally { await client.close(); }
}
