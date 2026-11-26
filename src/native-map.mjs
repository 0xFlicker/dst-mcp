import { setTimeout as sleep } from 'node:timers/promises';
import { captureRecordingFrame } from './obs.mjs';
import { worldNavigationKey } from './navigation.mjs';

export function renderNativeMap(frame, points, map) {
  const width = frame.readUInt32BE(16), height = frame.readUInt32BE(20);
  const [origin, east, north, corner] = points;
  const span = east.x - origin.x;
  if (!(width > 0 && height > 0 && span > 0) || north.z - origin.z !== span
    || Math.abs(corner.u - east.u - north.u + origin.u) > 0.002
    || Math.abs(corner.v - east.v - north.v + origin.v) > 0.002) {
    throw new Error('DST did not return a consistent native map projection.');
  }
  const project = ({ x, z }) => {
    const a = (x - origin.x) / span, b = (z - origin.z) / span;
    const u = origin.u + a * (east.u - origin.u) + b * (north.u - origin.u);
    const v = origin.v + a * (east.v - origin.v) + b * (north.v - origin.v);
    return [width * (1 + u) / 2, height * (1 - v) / 2];
  };
  const xAxis = project(east), zAxis = project(north), center = project(origin);
  if (Math.abs((xAxis[0] - center[0]) * (zAxis[1] - center[1]) - (xAxis[1] - center[1]) * (zAxis[0] - center[0])) < 1) {
    throw new Error('DST returned a flat native map projection.');
  }

  // Shade only cells with a client-visible sample. Mixed cells can be shoreline.
  const cellSize = 2;
  const cells = new Map();
  for (const point of map.coverage) {
    if (typeof point.passable !== 'boolean') continue;
    const x = Math.floor(point.x / cellSize) * cellSize, z = Math.floor(point.z / cellSize) * cellSize;
    const key = `${x},${z}`;
    const cell = cells.get(key) ?? { x, z, land: false, blocked: false };
    cell.land ||= point.passable;
    cell.blocked ||= !point.passable;
    cells.set(key, cell);
  }
  const areas = [...cells.values()].map(({ x, z, land, blocked }) => {
    const polygon = [[x, z], [x + cellSize, z], [x + cellSize, z + cellSize], [x, z + cellSize]]
      .map(([x, z]) => project({ x, z }).join(',')).join(' ');
    const fill = land && blocked ? 'url(#mixed)' : land ? '#6cd49b' : '#cb8aed';
    return `<polygon points="${polygon}" fill="${fill}"/>`;
  });
  const nodes = new Map(map.nodes.map(node => [node.id, node]));
  const segments = map.edges.map(({ a, b }) => {
    const [x1, y1] = project(nodes.get(a)), [x2, y2] = project(nodes.get(b));
    return `M${x1},${y1}L${x2},${y2}`;
  }).join(' ');
  const [x, y] = project(map.center);
  return {
    cells: cells.size, routes: map.edges.length,
    svg: `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <title>Native DST map with sampled areas and witnessed walking</title>
  <defs><pattern id="mixed" width="6" height="6" patternUnits="userSpaceOnUse"><path d="M0 6L6 0" stroke="#f2bb75" stroke-width="2"/></pattern></defs>
  <image width="${width}" height="${height}" href="data:image/png;base64,${frame.toString('base64')}"/>
  <g opacity="0.16">${areas.join('\n')}</g>
  <path d="${segments}" stroke="#1c2630" stroke-width="5" fill="none" stroke-linecap="round"/>
  <path d="${segments}" stroke="#66ffe1" stroke-width="2.5" fill="none" stroke-linecap="round"/>
  <circle cx="${x}" cy="${y}" r="9" fill="none" stroke="#ffffff" stroke-width="2"/>
  <g font-family="sans-serif" font-size="14">
    <rect x="18" y="${height - 57}" width="500" height="38" rx="6" fill="#101824" fill-opacity="0.90"/>
    <text x="30" y="${height - 33}" fill="#e1f7f5">Teal route · green land samples · purple blocked · hatched mixed</text>
  </g>
</svg>`,
  };
}

export async function captureNativeMap(bridge, state, map, recorder) {
  const id = bridge.requestMapCapture();
  const end = Date.now() + 4200;
  async function nextCapture(afterSeq) {
    while (Date.now() < end) {
      const current = bridge.snapshot();
      if (!current.connected || current.session !== state.session
        || worldNavigationKey(current.observation.world) !== map.world_key || !bridge.mapCaptureReady()) {
        throw new Error('The native map was interrupted by movement, danger, or a session change.');
      }
      const viewer = current.observation.viewer_map;
      const points = viewer?.capture?.points;
      if (current.age_ms <= 750 && current.observation_seq > afterSeq && viewer?.visible
        && viewer.capture?.id === id && points?.length === 4
        && points.every(point => ['x', 'z', 'u', 'v'].every(key => Number.isFinite(point[key])))) {
        return { seq: current.observation_seq, points };
      }
      await sleep(50);
    }
    throw new Error('The native map did not confirm a stable rendered view.');
  }
  try {
    const before = await nextCapture(state.observation_seq);
    const shot = await recorder(captureRecordingFrame);
    const after = await nextCapture(Math.max(before.seq, bridge.snapshot().observation_seq));
    if (before.points.some((point, i) => ['x', 'z', 'u', 'v']
      .some(key => Math.abs(point[key] - after.points[i][key]) > 0.001))) {
      throw new Error('The native map moved while OBS captured the frame.');
    }
    return { ...shot, points: before.points, ...renderNativeMap(shot.frame, before.points, map) };
  } finally {
    bridge.releaseMapCapture(id);
  }
}
