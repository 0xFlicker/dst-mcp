import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { resolveMapPython } from '../scripts/map-python.mjs';
import { projectRoot } from '../scripts/paths.mjs';

export const DEFAULT_V3_CHECKPOINT_URLS = Object.freeze({
  surface: new URL('../.local/map_model/v3/surface_unet_v3.pt', import.meta.url),
  caves: new URL('../.local/map_model/v3/caves_unet_v3.pt', import.meta.url),
});

// Only manage a local service we started. Existing servers keep their own lifecycle.
export async function startMapService() {
  if (process.env.DST_MAP_PREDICTOR_URL) return;
  if (!Object.values(DEFAULT_V3_CHECKPOINT_URLS).every(url => existsSync(url))) {
    console.warn('Map Oracle using client model. Missing MapUNet v3 checkpoints in .local/map_model/v3/.');
    return;
  }
  try {
    const res = await fetch('http://127.0.0.1:8768/health', { signal: AbortSignal.timeout(1500) });
    if (res.ok) return;
    console.warn('Port 8768 is occupied. Map Oracle will use the client model if prediction fails.');
    return;
  } catch (error) {
    if (error.cause?.code !== 'ECONNREFUSED') {
      console.warn('Map service health check failed:', error.message);
      return;
    }
  }
  const child = spawn(resolveMapPython(), ['-m', 'map_model.serve'], {
    cwd: projectRoot, stdio: 'inherit', windowsHide: true,
    env: { ...process.env, DST_MAP_LAUNCHER_PID: String(process.pid) },
  });
  child.on('error', err => console.error('Map server unavailable:', err.message));
  child.on('exit', code => console.warn('Map server exited:', code));
  return child;
}

// One selected overlay per client. Never await GPU work on the exchange path.
export class Oracle {
  serial = 0;
  poll(bridge) {
    const { observation: o, tasks, session, lifecycle } = bridge;
    const ui = o.map_oracle, shard = o.world?.shard, worldKey = tasks.navigationKey;
    const selected = ui?.selected_target;
    if (lifecycle !== 'in_game' || !selected || !worldKey || !o.player || o.observation_failed) {
      this.slot = null;
      return;
    }
    const target = selected;
    const key = JSON.stringify([session, worldKey, shard, selected]);
    if (this.slot?.key !== key) this.slot = { key, next: 0 };
    const slot = this.slot, now = bridge.clock(), client = tasks.mapPredictor;
    const tiles = client.tileMap.size(worldKey);
    if (!slot.pending && tiles >= 8 && now >= slot.next && !ui.completed &&
        (!slot.result || tiles - slot.tiles >= 4 || now - slot.at >= 12000)) {
      slot.pending = true;
      client.predict({ worldKey, shard, player: o.player, frontiers: o.fog_frontiers || [],
        targets: [target], backend: 'http', oracleOverlay: true }).then(res => {
        if (this.slot !== slot) return;
        const prediction = res.predictions?.[target];
        if (res.shard !== shard || !Array.isArray(prediction?.heat)) throw Error('Missing full map overlay. Restart map:serve.');
        slot.result = { id: session + '-' + (++this.serial), shard, selected, prediction };
        slot.error = null;
        slot.tiles = tiles;
        slot.at = bridge.clock();
        slot.next = slot.at + 2200;
      }).catch(error => {
        slot.result = null;
        slot.error = error.message;
        slot.next = bridge.clock() + 6000;
      }).finally(() => { slot.pending = false; });
    }
    if (slot.result && slot.result.id !== ui.full_id) return slot.result;
  }
}
