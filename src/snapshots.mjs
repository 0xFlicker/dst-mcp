import { mkdir, mkdtemp, readFile, rename, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { captureContext, captureIncident } from './incident.mjs';
import { captureNativeMap } from './native-map.mjs';
import { worldNavigationKey } from './navigation.mjs';
import { withRecorder } from './obs.mjs';

export const snapshotRoot = fileURLToPath(new URL('../.local/snapshots/', import.meta.url));

export async function latestSnapshot(root = snapshotRoot) {
  try {
    return { latest: JSON.parse(await readFile(join(root, 'latest.json'), 'utf8')) };
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
    return { latest: null };
  }
}

export function periodicSnapshots(bridge, { root = snapshotRoot, recorder = withRecorder,
  captureFrame = captureIncident, captureMap = captureNativeMap, onError = () => {} } = {}) {
  let latest, duration, mapPending = false, inFlight;
  let previousError;

  async function publish(next) {
    const pending = join(root, '.latest.tmp');
    await writeFile(pending, JSON.stringify(next, null, 2) + '\n', { mode: 0o600 });
    await rename(pending, join(root, 'latest.json'));
    latest = next;
  }

  async function poll() {
    const state = bridge.snapshot();
    const worldKey = worldNavigationKey(state.observation.world);
    if (!state.connected || state.lifecycle !== 'in_game' || state.age_ms > 1000
      || state.observation.observation_failed || !worldKey) return;
    const status = await recorder(call => call('GetRecordStatus'));
    if (!status.outputActive) {
      latest = undefined;
      duration = undefined;
      mapPending = false;
      return;
    }
    if (status.outputPaused || !Number.isFinite(status.outputDuration)) return;
    if (status.outputDuration < duration || latest && (latest.frame.session !== state.session
      || worldNavigationKey(latest.frame.world) !== worldKey)) {
      latest = undefined;
      mapPending = false;
    }
    duration = status.outputDuration;

    if (!latest || duration - latest.frame.recording_offset_ms >= 60_000) {
      if (bridge.snapshot().observation.viewer_map?.visible) return;
      const frame = await captureFrame(bridge, 'Periodic gameplay check-in', { root, recorder });
      if (frame.session !== state.session || worldNavigationKey(frame.world) !== worldKey) return;
      await publish({ frame, native_map: latest?.native_map ?? null });
      mapPending = true;
    }

    if (!mapPending || !bridge.viewerMapEnabled || !bridge.mapCaptureReady()) return;
    const context = captureContext(bridge);
    if (context.state.session !== latest.frame.session || context.worldKey !== worldKey) return;
    const native = await captureMap(bridge, context.state, context.map, recorder);
    if (native.recording.offset_ms < latest.frame.recording_offset_ms) return;
    await mkdir(root, { recursive: true, mode: 0o700 });
    const directory = await mkdtemp(join(root, 'map-'));
    const overlay = join(directory, 'map-overlay.svg'), frame = join(directory, 'native-map.png');
    await Promise.all([
      writeFile(overlay, native.svg, { flag: 'wx', mode: 0o600 }),
      writeFile(frame, native.frame, { flag: 'wx', mode: 0o600 }),
    ]);
    const nativeMap = { overlay, frame, captured_at: native.captured_at, recording: native.recording,
      sampled_cells: native.cells, walked_segments: native.routes };
    await publish({ ...latest, native_map: nativeMap });
    mapPending = false;
  }

  return () => {
    inFlight ??= poll().then(() => { previousError = undefined; }).catch(error => {
      if (error.message !== previousError) onError(error);
      previousError = error.message;
    }).finally(() => { inFlight = undefined; });
    return inFlight;
  };
}
