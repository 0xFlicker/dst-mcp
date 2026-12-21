import { sampleAt } from './track.mjs';

export const tools = ['pickaxe', 'torch', 'axe'];

// Time a set on the first observation that contains all its members. A spent
// torch or broken axe from an earlier sample cannot complete the set.
export function openingTimes(track, from) {
  const start = track.findIndex(f => f.t >= from - .0005);
  const first = track[start];
  if (!first?.fresh || Math.abs(first.t - from) > .0005)
    throw Error('Start the race on the first empty Day 1 observation with control.');
  const result = { axes: [] };
  let previous;
  for (let i=start; i<track.length; i++) {
    const f = track[i];
    if (f.leg !== first.leg || f.day !== 1) break;
    const elapsed = Math.round((f.t - from)*1000)/1000;
    for (const key of Object.keys(f.bag)) result[key] ??= elapsed;
    if (f.bag.axe && !previous?.bag.axe) result.axes.push(elapsed);
    if (f.bag.pickaxe && f.bag.torch) {
      result.pair ??= elapsed;
      if (f.bag.axe) result.kit ??= elapsed;
    }
    previous = f;
  }
  return result;
}

export function checkRace(clip) {
  for (const c of clip.right ? [clip,clip.right] : [clip]) {
    if (!c.lane?.trim() || !Number.isFinite(c.trailFrom)) throw Error('Race needs a lane name and trailFrom for each source.');
    if (Math.abs((c.at-c.trailFrom)-(clip.at-clip.trailFrom))>.0005)
      throw Error('Both lanes must start at equal elapsed time.');
    const last = sampleAt(c.track,c.at+c.seconds*(c.speed??1)-.034);
    if (!last || last.day!==1 || last.leg!==sampleAt(c.track,c.trailFrom)?.leg)
      throw Error('Keep each lane on one continuous Day 1.');
    c.splits = openingTimes(c.track, c.trailFrom);
  }
}
