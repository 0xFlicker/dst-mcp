// Project only the fields used in the edit. Session, player, target and world IDs
// stay in memory. Times in an edit are relative to the OBS recording in seconds.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { analyzeTrace } from '../behavior-runner.mjs';

export function clockOrigin({ start, clock }, root) {
  if (!!start === !!clock) throw Error('Give each recording one start UTC or clock file.');
  if (clock) {
    const row = JSON.parse(readFileSync(resolve(root, clock), 'utf8').split(/\r?\n/, 1)[0]);
    const elapsed = row.recording?.outputDuration;
    if (!Number.isFinite(elapsed) || elapsed < 0 || row.recording.outputPaused || !Number.isFinite(Date.parse(row.utc)))
      throw Error('Expected an unpaused OBS clock with UTC and elapsed milliseconds.');
    return Date.parse(row.utc) - elapsed;
  }
  if (!start.endsWith('Z') || !Number.isFinite(Date.parse(start))) throw Error('Use a UTC start ending in Z.');
  return Date.parse(start);
}

const creatures = new Set(['beefalo', 'spider', 'spider_dropper', 'crawlinghorror', 'terrorbeak', 'minotaur',
  'monkey', 'slurper', 'knight', 'bishop', 'rook', 'knight_nightmare', 'bishop_nightmare', 'rook_nightmare',
  'hound', 'bat', 'batnose', 'worm', 'killerbee', 'spider_warrior', 'tallbird', 'nightmarebeak', 'crawlingnightmare']);
const phases = new Set(['approach', 'disengage', 'herd_pace', 'herd_bait', 'bait', 'evade', 'punish', 'reacquire', 'clearance']);
const headwear = new Set(['footballhat', 'bat_boss', 'bat_boss_shadow', 'slurper']);
const supplies = ['axe','pickaxe','torch','hammer','flint','log','pigskin','twigs','goldnugget','backpack','hambat'];

// A change of hands is not a new pickup. Counts may already include held items.
export function openingBag(inventory) {
  const bag = {};
  for (const k of supplies) {
    const count = inventory?.counts?.[k];
    if (count > 0) bag[k] = count;
  }
  for (const i of Object.values(inventory?.equipped ?? {})) {
    if (supplies.includes(i?.prefab)) bag[i.prefab] ??= 1;
  }
  return bag;
}

export function meterChange(a,b) {
  if (!a || a.leg!==b.leg || b.t-a.t>.65) return null;
  const sanity=b.sanity-a.sanity, hunger=b.hunger-a.hunger;
  const lichen=a.lichen>b.lichen && hunger>0;
  if (Math.abs(sanity)>=5 || lichen) return {t:b.t, leg:b.leg, sanity, hunger, lichen};
  return null;
}

export function recordedTrack({ trace, origin, from, duration, tiles }) {
  const samples = [], ids = new Map();
  const msec = n => new Date(origin + Math.round(n * 1000)).toISOString();
  analyzeTrace({ trace, from: msec(from - 0.65), to: msec(from + duration + 0.65),
    onSample(f, o, leg) {
      if (tiles) {
        for (const p of [o.terrain, ...(o.map_samples ?? [])]) {
          if (typeof p?.passable!=='boolean' || !Number.isFinite(p.x) || !Number.isFinite(p.z)) continue;
          const x=Math.round(p.x/4)*4, z=Math.round(p.z/4)*4, key=x+','+z;
          // A walkable edge overhang doesn't mean the centre of a chasm is
          // walkable. Use the measurement closest to the centre of each tile.
          const d=(p.x-x)**2+(p.z-z)**2;
          if (!tiles.has(key) || tiles.get(key).d>d) tiles.set(key,{x,z,d,land:p.passable,web:p.web===true});
        }
      }
      const enc = o.local_control?.encounter;
      const mobs = [];
      for (const m of o.mobs ?? []) {
        if (!creatures.has(m.prefab) || m.dead || !m.target_id || !Number.isFinite(m.x) || !Number.isFinite(m.z)) continue;
        if (!ids.has(m.target_id)) ids.set(m.target_id, ids.size + 1);
        mobs.push({ id: ids.get(m.target_id), type: m.prefab, x: m.x, z: m.z, chasing: m.targeting_player === true });
      }
      const items = o.inventory?.items ?? [];
      const fuel = items.find(i => i.prefab === 'lantern' && i.location === 'equipped')?.percent;
      const head = o.inventory?.equipped?.head?.prefab;
      const hand = o.inventory?.equipped?.hands?.prefab;
      const wear = {};
      for (const i of items) {
        if (['axe','pickaxe','hammer'].includes(i.prefab) && Number.isFinite(i.percent))
          wear[i.prefab]=Math.round(i.percent*100);
      }
      samples.push({
        t: (f.t - origin) / 1000, leg, x: f.x, z: f.z, day: f.day, hp: f.hp, hunger: f.hunger,
        sanity: f.sanity, meat: (o.inventory?.counts?.meat ?? 0) + (o.inventory?.beard?.counts?.meat ?? 0),
        drops: o.targets?.filter(m => m.prefab === 'meat').length ?? 0,
        web: o.terrain?.web, map: o.viewer_map?.visible === true, mobs,
        bag: openingBag(o.inventory), wear,
        hand: ['axe','pickaxe','hammer','spear','hambat'].includes(hand)?hand:null,
        fresh: f.day === 1 && o.player?.prefab === 'wilson' && o.player.controls_enabled === true &&
          o.inventory?.items?.length === 0,
        lantern: Number.isFinite(fuel) ? Math.round(100 * fuel) : null,
        head: headwear.has(head) ? head : head ? 'other' : null,
        spareHelmets: items.filter(i => i.prefab === 'footballhat' && i.location === 'inventory').length,
        lichen: o.inventory?.counts?.cutlichen ?? 0,
        opponent: enc?.active && creatures.has(enc.prefab) ? enc.prefab : undefined,
        phase: enc?.active && phases.has(enc.phase) ? enc.phase : null,
        dodges: enc?.active ? enc.dodges : undefined, swings: enc?.active ? enc.observed_swings : undefined,
        guardian: f.guardian?.connected === true
      });
    }
  });
  return samples;
}

// Animate positions only across adjacent observations. Never award pickups,
// damage, or changes of target early, or continue a trail after a disappearance.
export function sampleAt(samples, t) {
  let lo = 0, hi = samples.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (samples[mid].t <= t) lo = mid + 1;
    else hi = mid;
  }
  const a = samples[lo - 1], b = samples[lo];
  if (!a || t - a.t > 0.65) return null;
  if (!b || a.leg !== b.leg || b.t - a.t > 0.65) return a;
  const w = (t - a.t) / (b.t - a.t);
  function tween(p, q) {
    if (!q || Math.hypot(p.x - q.x, p.z - q.z) > 8) return p;
    return { ...p, x: p.x + (q.x - p.x) * w, z: p.z + (q.z - p.z) * w };
  }
  return { ...tween(a, b), mobs: a.mobs.map(m => tween(m, b.mobs.find(n => n.id === m.id))) };
}

export function describeTrack(samples, from, seconds) {
  const live = samples.filter(f => f.t >= from && f.t < from + seconds);
  if (!live.length) throw Error('No living observations in this cut.');
  const first = live[0], last = live.at(-1);
  const summary = f => ({ day: f.day, hp: f.hp, hunger: f.hunger, sanity: f.sanity, meat: f.meat });
  return {
    samples: live.length, start: summary(first), end: summary(last),
    visibleMap: live.some(f => f.map), webSamples: live.filter(f => f.web).length,
    maxPursuit: Math.max(...live.map(f => f.mobs.filter(m => m.chasing).length)),
    sighted: live.some(f => f.guardian)
  };
}
