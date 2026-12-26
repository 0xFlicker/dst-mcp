// Actor decisions in the arena use the same client observations as gameplay.
// The fixture's authoritative pursuit and hit measurements enter scoring only.
import { workspaceLit } from '../src/survival.mjs';

export const isBeefaloPair = scenario => ['beefalo_pair', 'beefalo_pair_dusk'].includes(scenario);
const point = value => Number.isFinite(value?.x) && Number.isFinite(value?.z);
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const interesting = new Set(['herd_disengage', 'herd_bait', 'herd_split', 'herd_return', 'attack_commit', 'swing_observed', 'death_observed']);
const observedSplit = new Set(['observed_deaggro_and_separation', 'observed_stationary_nonpursuit_and_separation']);
const equip = item => ({ name: 'dst_equip', args: { item_id: String(item.item_id) } });

export class ObservedBeefaloPair {
  constructor(startSeq) {
    this.startSeq = startSeq;
    this.ids = [];
    this.events = new Map();
    this.dead = new Set();
    this.trail = [];
    this.lastPos = new Map();
    this.maxDistFrom = new Map();
    this.reboundIds = [];
    this.checkedLastPos = false;
  }

  receive(action) {
    let confirmed = false;
    for (const mob of action.result?.confirmed_kills ?? []) {
      if (mob.prefab === 'beefalo' && this.ids.includes(String(mob.target_id))) {
        this.dead.add(String(mob.target_id));
        confirmed = true;
      }
    }
    return confirmed;
  }

  observe(observation, trace) {
    const mobs = (observation.mobs ?? []).filter(m => m.prefab === 'beefalo' && m.target_id != null);
    if (!this.ids.length) {
      const visible = [...new Set(mobs.filter(m => !m.dead).map(m => String(m.target_id)))];
      if (visible.length > 2) throw Error('Additional visible beefalo would contaminate this pair trial.');
      if (visible.length === 2) this.ids = visible;
    }
    for (const row of trace) {
      if (row.seq <= this.startSeq || !interesting.has(row.event)) continue;
      this.events.set(row.seq, row);
      if (row.event === 'death_observed' && row.prefab === 'beefalo' && this.ids.includes(String(row.target_id)))
        this.dead.add(String(row.target_id));
    }
    for (const mob of mobs) {
      const mid = String(mob.target_id);
      if (mob.dead && this.ids.includes(mid)) this.dead.add(mid);
      else if (!mob.dead && this.ids.includes(mid) && point(mob)) this.lastPos.set(mid, { x: mob.x, z: mob.z });
    }
    const actor = observation.player;
    if (!this.dead.size && point(actor) && (!this.trail.length || distance(actor, this.trail.at(-1)) >= 6)) {
      this.trail.push({x: actor.x, z: actor.z});
    }
    if (point(actor) && this.ids.length === 2) {
      for (const id of this.ids) {
        if (this.dead.has(id)) continue;
        const ref = this.lastPos.get(id) ?? this.trail[0];
        if (ref) {
          const d = distance(actor, ref);
          if (d > (this.maxDistFrom.get(id) ?? 0)) this.maxDistFrom.set(id, d);
        }
      }
    }
    // 0.20.5: When Wilson pulls Beefalo #1 >40u away, Beefalo #2 leaves DST's ~64u client
    // entity replication ring and receives a fresh local GUID upon returning. Rebind cleanly
    // when exactly one alive beefalo reappears near the original partner's last witnessed spot.
    if (this.ids.length === 2 && this.dead.size === 1) {
      const otherId = this.ids.find(id => !this.dead.has(id));
      const aliveMobs = mobs.filter(m => !m.dead && !this.dead.has(String(m.target_id)));
      const otherVisible = aliveMobs.some(m => String(m.target_id) === otherId);
      if (!otherVisible && aliveMobs.length === 1) {
        const cand = aliveMobs[0];
        const candId = String(cand.target_id);
        const prevPos = this.lastPos.get(otherId);
        const leftReplication = (this.maxDistFrom.get(otherId) ?? 0) >= 40;
        const nearLastSeen = !prevPos || !point(cand) || distance(cand, prevPos) <= 45;
        if (leftReplication && nearLastSeen) {
          const slot = this.ids.indexOf(otherId);
          this.ids[slot] = candId;
          this.reboundIds.push({ from: otherId, to: candId });
          if (point(cand)) this.lastPos.set(candId, { x: cand.x, z: cand.z });
        }
      }
    }
  }

  // Only the first engagement may start against the neutral pair. After its
  // confirmed kill, find the remaining observed animal along Wilson's own trail.
  next(observation, { maxDistance = 35 } = {}) {
    if (this.ids.length !== 2 || this.dead.size === 2) return null;
    const aliveVisible = (observation.mobs ?? []).filter(m => this.ids.includes(String(m.target_id))
      && !this.dead.has(String(m.target_id)) && !m.dead && m.attackable === true && m.distance <= 35)
      .sort((a,b) => a.distance - b.distance);
    const target = aliveVisible.find(m => m.distance <= maxDistance) ?? null;
    const farTarget = !target ? (aliveVisible[0] ?? null) : null;
    const items = observation.inventory?.items ?? [];
    const hands = observation.inventory?.equipped?.hands?.prefab;
    const night = observation.world?.phase === 'night';
    if (target && (!night || workspaceLit(observation, target))) {
      if (hands === 'axe') return { name: 'dst_attack', args: { target_id: String(target.target_id) } };
      const axe = items.find(i => i.prefab === 'axe' && i.item_id);
      if (axe) return equip(axe);
      throw Error('No usable axe remains for the next beefalo.');
    }
    if (this.dead.size !== 1) return null;
    if (night && hands !== 'torch') {
      const torch = items.find(i => i.prefab === 'torch' && i.item_id && i.percent > 0);
      if (torch) return equip(torch);
      const placed = (observation.targets ?? []).filter(t => t.prefab === 'torch' && t.action === 'PICKUP'
        && t.approach?.reachable === true && t.distance <= 12 && workspaceLit(observation, t))
        .sort((a,b) => a.distance - b.distance)[0];
      if (placed) return { name: 'dst_harvest', args: { target_id: String(placed.target_id) } };
      if (observation.recipes?.torch?.can_build) return { name: 'dst_craft', args: { recipe: 'torch' } };
      if (!workspaceLit(observation)) throw Error('Cannot leave the first kill in the dark without usable light.');
    }
    while (this.trail.length && distance(observation.player, this.trail.at(-1)) <= 2) this.trail.pop();
    if (!this.trail.length && !this.checkedLastPos) {
      const otherId = this.ids.find(id => !this.dead.has(id));
      const otherPos = otherId ? this.lastPos.get(otherId) : null;
      if (otherPos && point(observation.player)) {
        const gap = distance(observation.player, otherPos);
        if (gap > 4 && gap <= 64) {
          this.checkedLastPos = true;
          this.trail.push({ x: otherPos.x, z: otherPos.z });
        }
      }
    }
    const next = this.trail.at(-1);
    // Close on the observed remaining animal if it is nearby. While it is
    // outside view, retrace only ground actually walked during the first duel.
    if (night && hands === 'torch' && target && point(target) && (target.distance <= 12 || !next)) {
      const gap = distance(observation.player, target);
      if (gap > 4) {
        const step = Math.min(8, gap - 3) / gap;
        return { name: 'dst_move_to', args: { x: observation.player.x + (target.x - observation.player.x) * step,
          z: observation.player.z + (target.z - observation.player.z) * step } };
      }
      if (observation.player.skills?.includes('wilson_torch_7') && observation.recipes?.torch?.can_build)
        return { name: 'dst_toss_torch', args: { x: observation.player.x, z: observation.player.z } };
      throw Error('The remaining beefalo is outside usable combat light.');
    }
    if (farTarget && point(farTarget) && (!next || !night || hands === 'torch' || workspaceLit(observation, farTarget))) {
      const gap = distance(observation.player, farTarget);
      if (gap > maxDistance - 4) {
        const step = Math.min(12, gap - (maxDistance - 6)) / gap;
        const dest = {
          x: observation.player.x + (farTarget.x - observation.player.x) * step,
          z: observation.player.z + (farTarget.z - observation.player.z) * step,
        };
        if (!night || hands === 'torch' || workspaceLit(observation, dest)) {
          return { name: 'dst_move_to', args: dest };
        }
      }
    }
    if (!next) throw Error('The remaining beefalo could not be reacquired along the witnessed return path.');
    if (distance(observation.player, next) > 64) throw Error('No continuous witnessed return to the other beefalo.');
    if (night && hands !== 'torch' && !workspaceLit(observation, next)) throw Error('Cannot cross an unlit return leg without a torch.');
    return { name: 'dst_move_to', args: next };
  }

  evidence() {
    return {
      client_ids: this.ids,
      client_deaths: [...this.dead],
      events: [...this.events.values()].sort((a,b) => a.seq - b.seq),
      ...(this.reboundIds.length ? { rebound_ids: this.reboundIds } : {}),
    };
  }
}

export function scoreHerdSplit(scenario, pair, server, { backend = 'legacy' } = {}) {
  const ids = new Set(pair?.client_ids ?? []), rows = pair?.events ?? [];
  const measured = server?.herd;
  const nightTrial = scenario === 'beefalo_pair_dusk';
  const bothDead = ids.size === 2 && [...ids].every(id => pair.client_deaths.includes(id));
  if (backend === 'rl' || backend === 'lua') {
    const crossedNight = !nightTrial || (measured?.first_both_phase === 'dusk' && measured.dusk_seen === true
      && measured.night_seen === true && measured.first_split_hit_phase === 'night');
    const partnerDist = measured?.first_split_hit_partner_distance;
    const safePhysicalSplit = Number.isFinite(partnerDist) && partnerDist > 30;
    const complete = bothDead && safePhysicalSplit && crossedNight
      && measured?.both_chased === true && measured.same_herd === true
      && measured.split_seen === true && measured.hits_after_split > 0
      && measured.group_hits === 0 && measured.group_hits_after_split === 0;
    return {
      complete, backend, client_ids: [...ids], client_deaths: pair?.client_deaths ?? [],
      group: null, first_bait: null, bait: null, split: null, turn: null, swing: null,
      attacks_before_turn: null, bait_to_split_s: null, split_to_swing_s: null,
      crossed_night: nightTrial ? crossedNight : null,
      first_split_hit_partner_distance: Number.isFinite(partnerDist) ? partnerDist : null,
    };
  }
  let group, firstBait, bait, split, turn, swing, attacksBeforeTurn = 0;
  for (const row of rows) {
    if (row.event === 'herd_disengage' && ids.has(row.target_id) && ids.has(row.second_id) && row.target_id !== row.second_id) {
      group = row; bait = split = turn = null;
    } else if (group && row.event === 'herd_bait' && ids.has(row.target_id) && ids.has(row.separated_id) && row.target_id !== row.separated_id) {
      bait = row;
      firstBait ??= row;
    } else if (group && row.event === 'herd_split' && ids.has(row.target_id) && ids.has(row.separated_id)
      && row.target_id !== row.separated_id && observedSplit.has(row.evidence)) {
      split = row; turn = null; attacksBeforeTurn = 0;
    } else if (split && !turn && row.event === 'attack_commit' && row.target_id === split.target_id) {
      attacksBeforeTurn++;
    } else if (split && row.event === 'herd_return' && row.target_id === split.target_id
      && ['observed_recovery', 'bait'].includes(row.trigger)) {
      turn = row;
    } else if (turn && row.event === 'swing_observed' && row.target_id === turn.target_id) {
      swing = row; break;
    }
  }
  const crossedNight = !nightTrial || (measured?.first_both_phase === 'dusk' && measured.dusk_seen === true
    && measured.night_seen === true && measured.first_split_hit_phase === 'night' && turn?.world_phase === 'night');
  const baitMatched = Boolean(bait && split && bait.target_id === split.target_id && bait.seq < split.seq);
  // The fixture samples this distance only on an actual damaging hit to the
  // sole pursuer while both original animals are alive. Do not infer a safe
  // strike from a stationary or out-of-view client replica alone.
  const safePhysicalSplit = split?.evidence !== 'observed_stationary_nonpursuit_and_separation'
    || Boolean(measured?.first_split_hit_target && Number.isFinite(measured.first_split_hit_partner_distance)
      && measured.first_split_hit_partner_distance > 30);
  const complete = bothDead && baitMatched && safePhysicalSplit && Boolean(swing) && attacksBeforeTurn <= 1 && crossedNight && measured?.both_chased === true
    && measured.same_herd === true && measured.split_seen === true && measured.hits_after_split > 0
    && measured.group_hits === 0 && measured.group_hits_after_split === 0;
  return { complete, client_ids: [...ids], client_deaths: pair?.client_deaths ?? [], group, first_bait: firstBait, bait, split, turn, swing,
    attacks_before_turn: turn ? attacksBeforeTurn : null,
    bait_to_split_s: baitMatched ? split.at - bait.at : null,
    split_to_swing_s: swing && split ? swing.at - split.at : null, crossed_night: nightTrial ? crossedNight : null };
}
