import { createHash, randomUUID } from 'node:crypto';
import { readFile } from 'node:fs/promises';

const configFile = new URL('../.local/obs-portable/config/obs-studio/plugin_config/obs-websocket/config.json', import.meta.url);
const digest = text => createHash('sha256').update(text).digest('base64');

export async function captureRecordingFrame(call) {
  const { currentProgramSceneName: scene } = await call('GetCurrentProgramScene');
  if (!scene) throw new Error('OBS did not report its active DST scene.');
  const before = await call('GetRecordStatus');
  if (!before.outputActive || before.outputPaused) throw new Error('Start or resume the DST recording before capturing an incident.');
  const { imageData } = await call('GetSourceScreenshot', { sourceName: scene, imageFormat: 'png', imageWidth: 1280 });
  const capturedAt = new Date().toISOString();
  const after = await call('GetRecordStatus');
  if (!after.outputActive || after.outputPaused || !Number.isFinite(before.outputDuration)
    || !Number.isFinite(after.outputDuration) || after.outputDuration < before.outputDuration) {
    throw new Error('The OBS recording changed during incident capture.');
  }
  const prefix = 'data:image/png;base64,';
  if (typeof imageData !== 'string' || !imageData.startsWith(prefix)) throw new Error('OBS did not return a PNG frame.');
  const frame = Buffer.from(imageData.slice(prefix.length), 'base64');
  if (frame.subarray(0, 8).toString('hex') !== '89504e470d0a1a0a') throw new Error('OBS returned an invalid PNG frame.');
  return { frame, scene, captured_at: capturedAt, recording: {
    offset_ms: Math.round((before.outputDuration + after.outputDuration) / 2),
    before_ms: before.outputDuration, after_ms: after.outputDuration,
  } };
}

// One authenticated OBS v5 session per operation. Closing the socket leaves
// the recording running independently of MCP client connections.
export async function withRecorder(operation) {
  const config = JSON.parse(await readFile(configFile, 'utf8'));
  if (!config.auth_required || !config.server_password) throw Error('The DST recorder needs authenticated WebSocket control.');
  const socket = new WebSocket('ws://127.0.0.1:' + config.server_port);
  const pending = new Map();
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => fail(Error('DST recorder timed out. Check the portable OBS instance.')), 15000);
    function fail(error) {
      for (const request of pending.values()) request.reject(error);
      pending.clear();
      reject(error);
      clearTimeout(timer);
      socket.close();
    }
    function call(requestType, requestData = {}) {
      return new Promise((resolve, reject) => {
        const requestId = randomUUID();
        pending.set(requestId, { resolve, reject });
        socket.send(JSON.stringify({ op: 6, d: { requestId, requestType, requestData } }));
      });
    }
    socket.onerror = () => fail(Error('Cannot connect to the isolated DST recorder.'));
    socket.onclose = () => { clearTimeout(timer); if (pending.size) fail(Error('DST recorder disconnected.')); else reject(Error('DST recorder closed.')); };
    socket.onmessage = async ({ data }) => {
      try {
        const { op, d } = JSON.parse(data);
        if (op === 0) {
          const auth = d.authentication;
          if (!auth) throw Error('Expected an authenticated DST recorder.');
          const authentication = digest(digest(config.server_password + auth.salt) + auth.challenge);
          socket.send(JSON.stringify({ op: 1, d: { rpcVersion: 1, eventSubscriptions: 0, authentication } }));
        } else if (op === 2) {
          const profile = await call('GetProfileList'), scene = await call('GetSceneCollectionList');
          if (profile.currentProfileName !== 'DST' || scene.currentSceneCollectionName !== 'DST') throw Error('Select the isolated DST profile and collection.');
          resolve(await operation(call));
          clearTimeout(timer);
          socket.close();
        } else if (op === 7) {
          const waiter = pending.get(d.requestId);
          if (!waiter) return;
          pending.delete(d.requestId);
          if (d.requestStatus.result) waiter.resolve(d.responseData ?? {});
          else waiter.reject(Error(d.requestType + ': ' + (d.requestStatus.comment ?? d.requestStatus.code)));
        }
      } catch (error) { fail(error); }
    };
  });
}
