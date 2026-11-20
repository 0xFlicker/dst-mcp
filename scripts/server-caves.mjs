import { EventEmitter } from 'node:events';
import { validateOperation } from './server-operations.mjs';
import { randomUUID } from 'node:crypto';

// Both native processes share one storage lease. Losing either process ends
// the run, including during startup and while the player is migrating.
export class CaveCluster extends EventEmitter {
  constructor(master, caves, lease, onLog) {
    super();
    this.storageRoot = master.storageRoot;
    this.shards = [master, caves];
    this.ready = Promise.all(this.shards.map(shard => shard.ready)).then(() => {
      onLog('DST cave cluster ready; Master and Caves have connected to each other.');
      return this;
    });
    this.ready.catch(error => {
      onLog(`Cave cluster could not become ready: ${error.message}`);
      this.shutdown();
    });
    for (const shard of this.shards) {
      shard.on('control_error', error => this.emit('control_error', error));
      shard.exit.then(() => this.shutdown());
    }
    this.exit = Promise.all(this.shards.map(shard => shard.exit)).then(async ([Master, Caves]) => {
      const saved = Master.saved === true && Caves.saved === true;
      const result = { code: saved ? 0 : 1, saved, shards: { Master, Caves } };
      try { await lease.release(); }
      catch (error) { result.code = 1; result.error = error.message; }
      onLog(`DST cave cluster stopped: ${JSON.stringify(result)}`);
      return result;
    });
  }

  shutdown() {
    if (!this.stopping) {
      this.stopping = true;
      for (const shard of this.shards) shard.shutdown();
    }
    return this.exit;
  }

  async request(input) {
    const q = validateOperation({ ...input, id: input?.id ?? randomUUID() });
    if (q.op === 'shutdown') return this.shutdown();
    if (!['status', 'snapshots'].includes(q.op)) throw new Error('Paired cave clusters support status, snapshots, and save-and-shutdown. Single-shard checkpoint and rollback cannot operate on this world.');
    await this.ready;
    const [Master, Caves] = await Promise.all(this.shards.map(shard => shard.request(q)));
    return { Master, Caves };
  }
}
