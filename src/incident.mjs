import { mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { worldNavigationKey } from './navigation.mjs';
import { captureRecordingFrame, withRecorder } from './obs.mjs';
import { captureNativeMap } from './native-map.mjs';

const incidents = fileURLToPath(new URL('../.local/incidents/', import.meta.url));
const radius = 48;
const hasPosition = point => Number.isFinite(point?.x) && Number.isFinite(point?.z);

function localMap(state, memory, worldKey) {
  const { player, map_samples, structures, terrain } = state.observation;
  const nearby = point => hasPosition(point) && Math.abs(point.x - player.x) <= radius
    && Math.abs(point.z - player.z) <= radius;
  const nodes = (memory?.nodes ?? []).filter(nearby);
  const ids = new Set(nodes.map(node => node.id));
  const samples = [...(memory?.coverage ?? []), ...(map_samples ?? []), terrain].filter(nearby);
  const coverage = new Map(samples.map(sample => [`${sample.x},${sample.z}`, sample]));
  return {
    world_key: worldKey,
    center: { x: player.x, z: player.z },
    radius,
    nodes,
    edges: (memory?.edges ?? []).filter(edge => ids.has(edge.a) && ids.has(edge.b)),
    coverage: [...coverage.values()],
    frontiers: (memory?.frontiers ?? []).filter(nearby),
    landmarks: (memory?.structures ?? structures ?? []).filter(nearby)
      .map(({ x, z, prefab }) => ({ x, z, prefab })),
  };
}

const xml = value => String(value).replace(/[&<>]/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[ch]);

function renderMap({ center, nodes, edges, coverage, frontiers, landmarks }) {
  const x = point => 240 + 5 * (point.x - center.x);
  const y = point => 240 - 5 * (point.z - center.z);
  const dot = (point, r, color) => `<circle cx="${x(point)}" cy="${y(point)}" r="${r}" fill="${color}"/>`;
  const byId = new Map(nodes.map(node => [node.id, node]));
  const routes = edges.map(({ a, b }) => {
    const start = byId.get(a), end = byId.get(b);
    return `<line x1="${x(start)}" y1="${y(start)}" x2="${x(end)}" y2="${y(end)}"/>`;
  });
  return `<svg xmlns="http://www.w3.org/2000/svg" width="480" height="526" viewBox="0 0 480 526">
  <title>Local witnessed DST terrain around Wilson</title>
  <rect width="480" height="526" fill="#14191f"/>
  <svg width="480" height="480" viewBox="0 0 480 480">
    ${coverage.map(point => dot(point, 4, point.passable === false ? '#8f6e9b' : point.road ? '#cdba8e' : '#526474')).join('\n')}
    <g stroke="#64d6c0" stroke-width="2.5">${routes.join('\n')}</g>
    ${nodes.map(point => dot(point, 2, '#64d6c0')).join('\n')}
    ${frontiers.map(point => dot(point, 3, '#fabd62')).join('\n')}
    ${landmarks.map(point => `${dot(point, 3, '#eb98b5')}<text x="${x(point) + 5}" y="${y(point) - 4}" fill="#f0b4cb" font-size="9">${xml(point.prefab)}</text>`).join('\n')}
    ${dot(center, 6, '#ffffff')}
  </svg>
  <g font-family="sans-serif" font-size="12" fill="#d6dce1">
    <text x="12" y="498">Wilson (${center.x.toFixed(1)}, ${center.z.toFixed(1)}) · 96 units wide · +x right, +z up</text>
    <text x="12" y="516">Teal walked · purple blocked sample · amber frontier · pink landmark</text>
  </g>
</svg>`;
}

export function captureContext(bridge) {
  const state = bridge.snapshot();
  const { player, world } = state.observation;
  const worldKey = worldNavigationKey(world);
  if (!state.connected || !['in_game', 'ghost'].includes(state.lifecycle)
    || state.observation.observation_failed || !Number.isFinite(state.age_ms) || state.age_ms > 1000
    || !worldKey || !hasPosition(player)) {
    throw new Error('Incident capture requires a fresh client position in the world.');
  }
  const memory = bridge.tasks.navigationKey === worldKey ? bridge.tasks.navigation : null;
  return { state, map: localMap(state, memory, worldKey), worldKey };
}

export async function captureIncident(bridge, note, { root = incidents, recorder = withRecorder, nativeMap = false } = {}) {
  const requestedAt = new Date().toISOString();
  const { state, map, worldKey } = captureContext(bridge);
  const { player, world, adapter, viewer_map } = state.observation;
  const actions = bridge.recentActions(state.session);
  const { frame, scene, captured_at, recording } = await recorder(captureRecordingFrame);
  const current = bridge.snapshot();
  if (!current.connected || current.session !== state.session || worldNavigationKey(current.observation.world) !== worldKey) {
    throw new Error('The DST session or shard changed during incident capture.');
  }
  const native = nativeMap ? await captureNativeMap(bridge, state, map, recorder)
    .catch(error => ({ error: error.message })) : null;

  await mkdir(root, { recursive: true, mode: 0o700 });
  const directory = await mkdtemp(join(root, 'incident-'));
  const files = { frame: 'frame.png', map: 'map.svg', map_data: 'map.json', actions: 'actions.json' };
  if (native?.frame) Object.assign(files, { native_map: 'native-map.png', overlay: 'map-overlay.svg' });
  const metadata = {
    note, requested_at: requestedAt, captured_at, recording: { scene, ...recording },
    session: state.session, observation_seq: state.observation_seq, observation_age_ms: state.age_ms,
    world: { id: world.id, shard: world.shard, day: world.day, nightmare_phase: world.nightmare_phase },
    player: { ...map.center, health: player.health?.current, hunger: player.hunger?.current, in_light: player.in_light },
    screen: state.observation.screen, viewer_map_visible: viewer_map?.visible,
    bridge_build: state.runtime_build?.sha256, adapter_version: adapter?.version,
    lifecycle: state.lifecycle, local_control: state.local_control, active_action: state.active_action,
    ...(native?.frame ? { native_map: { projection: native.points, recording: native.recording,
      sampled_cells: native.cells, walked_segments: native.routes } } : {}),
    ...(native?.error ? { native_map_error: native.error } : {}),
    files,
  };
  const json = value => JSON.stringify(value, null, 2) + '\n';
  await Promise.all([
    writeFile(join(directory, files.frame), frame, { flag: 'wx', mode: 0o600 }),
    writeFile(join(directory, files.map), renderMap(map), { flag: 'wx', mode: 0o600 }),
    writeFile(join(directory, files.map_data), json(map), { flag: 'wx', mode: 0o600 }),
    writeFile(join(directory, files.actions), json(actions), { flag: 'wx', mode: 0o600 }),
    ...(native?.frame ? [
      writeFile(join(directory, files.native_map), native.frame, { flag: 'wx', mode: 0o600 }),
      writeFile(join(directory, files.overlay), native.svg, { flag: 'wx', mode: 0o600 }),
    ] : []),
  ]);
  const manifest = join(directory, 'incident.json');
  await writeFile(manifest, json(metadata), { flag: 'wx', mode: 0o600 });
  return { manifest, frame: join(directory, files.frame), map: join(directory, files.map),
    map_data: join(directory, files.map_data), actions: join(directory, files.actions),
    recording_offset_ms: recording.offset_ms, captured_at, session: state.session, world: metadata.world,
    ...(native?.frame ? { native_map: join(directory, files.native_map), overlay: join(directory, files.overlay),
      native_map_offset_ms: native.recording.offset_ms, walked_segments: native.routes, sampled_cells: native.cells } : {}),
    ...(native?.error ? { native_map_error: native.error } : {}) };
}
