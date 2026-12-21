import { readFileSync, existsSync } from 'node:fs';
import { basename, dirname, resolve } from 'node:path';
import { clockOrigin, describeTrack, recordedTrack } from './track.mjs';
import { junction } from './junction.mjs';
import { checkRace } from './opening.mjs';
import { prepareChart } from './field.mjs';
import { matchDuel } from './combat.mjs';

export function validateCut({ at, seconds, zoom = 1, center = [.5, .5], gamma = 1, captions = [], show, speed, gainDb = 0, graphic }, split = false) {
  if (![at, seconds, zoom, gamma, ...center].every(Number.isFinite) || at < 0 || seconds < .1 ||
      seconds > 600 || zoom < 1 || zoom > 5 || gamma < .1 || gamma > 3 || center.length !== 2)
    throw Error('Invalid cut timing, crop or gamma.');
  if (!Number.isFinite(gainDb) || gainDb < -60 || gainDb > 24) throw Error('Check the audio gain in dB.');
  if (![1,2,4,8,16,32].includes(speed ?? 1) || (split && !['race','duel'].includes(graphic) && (speed ?? 1) !== 1) ||
      Math.abs(Math.round(seconds * 30) - seconds * 30) > .0001)
    throw Error('Cut on 1/30 second boundaries. Use powers of two from 1x to 32x, and 1x for comparison and arrival shots.');
  for (const [i, c] of center.entries()) {
    const half = (split && i === 0 ? .25 : .5) / zoom;
    if (c < half - 1e-6 || c > 1 - half + 1e-6) throw Error('Crop extends outside the recording.');
  }
  let end = 0;
  for (const [a, b, text] of captions) {
    if (!Number.isFinite(a) || !Number.isFinite(b) || !text?.trim() || a < end || b <= a || b > seconds)
      throw Error('Check caption text, order and duration.');
    end = b;
  }
  if (show && !(show[0] >= 0 && show[1] > show[0] && show[1] <= seconds))
    throw Error('Invalid graphic timing.');
}

// Each shot gets a fresh projection, including on a restore of the same world.
// Do not carry track IDs or previous state across an editorial cut.
export function loadEdit(project, { media, trace, chapter } = {}) {
  const { sources, chapters, title, encounters } = JSON.parse(readFileSync(project, 'utf8'));
  const dir = dirname(project), names = new Set();
  const surveys = new Map();
  function loadSource(shot, split, routes) {
    validateCut(shot, split);
    const src = sources[shot.source];
    if (!src || !media || basename(src.file) !== src.file || !/\.mp4$/i.test(src.file))
      throw Error('Set --media and reference an MP4 basename in sources.');
    const file = resolve(media, src.file);
    if (!existsSync(file)) throw Error('Missing video for ' + shot.source);
    const origin = clockOrigin(src, dir);
    const seconds = shot.seconds * (shot.speed ?? 1), from = shot.trailFrom ?? shot.at;
    if (!(from >= 0 && from <= shot.at)) throw Error('Trail must start at or before the cut.');
    const track = routes?.get(shot.source) ?? recordedTrack({ trace, origin, from, duration: shot.at - from + seconds });
    const evidence = describeTrack(track, shot.at, seconds);
    if (evidence.visibleMap) console.warn('Native map visible in ' + shot.source + ' at ' + shot.at);
    const bed = shot.music && resolve(dir,shot.music);
    if (bed && (!existsSync(bed) || !/\.wav$/i.test(bed))) throw Error('Expected a local WAV music cue.');
    if (shot.graphic==='field') {
      const { from: zero, first, title, tone }=src;
      if (!Number.isFinite(zero) || zero<0 || zero>shot.at || !title || !first) throw Error('Field graphics need a source title, from and first times.');
      const field={zero,first,title,tone};
      if (shot.mode!=='lab') {
        if (!src.survey) throw Error('Set a local survey file.');
        if (!surveys.has(shot.source)) surveys.set(shot.source, JSON.parse(readFileSync(resolve(dir,src.survey),'utf8')));
        const route=surveys.get(shot.source);
        if (route.from!==zero || route.seconds+.001<shot.at-zero+seconds) throw Error('Survey does not cover the cut.');
        field.route=route;
      }
      const chart=shot.window && prepareChart(field.route,shot.window,shot.loop);
      return { ...shot, field, chart, bed, file, track, evidence };
    }
    return { ...shot, bed, file, track, evidence };
  }
  const selected = chapters.filter(ch => !chapter || ch.name === chapter);
  if (!selected.length) throw Error('Choose an existing chapter.');
  const result = selected.map(ch => {
    if (!/^[a-z0-9][a-z0-9-]*$/.test(ch.name) || ch.name==='highlights' || names.has(ch.name) || !ch.clips.length)
      throw Error('Expected a unique chapter name with clips.');
    names.add(ch.name);
    let duration = 0;
    let routes, chart;
    if (ch.junction) {
      routes = new Map();
      const tiles = new Map();
      for (const shot of ch.clips) {
        validateCut(shot);
        if (shot.graphic!=='junction' || shot.right) throw Error('Use one junction graphic for the whole chapter.');
        if (routes.has(shot.source)) continue;
        const origin=clockOrigin(sources[shot.source],dir);
        const shots=ch.clips.filter(c=>c.source===shot.source);
        const from=Math.min(...shots.map(c=>c.at));
        const end=Math.max(...shots.map(c=>c.at+c.seconds*(c.speed??1)));
        const path=recordedTrack({trace, origin, from, duration:end-from, tiles});
        routes.set(shot.source,path.filter(p=>p.t>=from && p.t<=end));
      }
      chart=junction(ch.junction,routes,tiles);
    }
    const clips = ch.clips.map(shot => {
      if (shot.graphic==='junction' && !chart) throw Error('Specify a junction in the chapter.');
      const clip = loadSource(shot, !!shot.right, routes);
      if (chart) clip.chart=chart;
      if (shot.right) {
        if (shot.right.speed != null && shot.right.speed !== (shot.speed ?? 1)) throw Error('Use one speed for both lanes.');
        clip.right = loadSource({ ...shot.right, graphic: shot.graphic, seconds: shot.seconds, speed: shot.speed }, true);
      }
      if (shot.graphic==='race') checkRace(clip);
      else if (shot.graphic==='duel') matchDuel(clip,encounters);
      else if (!!shot.right !== ['arrival','compare'].includes(shot.graphic)) throw Error('Check split-screen sources.');
      clip.offset = duration;
      duration = Math.round((duration + shot.seconds) * 30) / 30;
      return clip;
    });
    return { ...ch, clips, duration };
  });
  return { title, chapters: result };
}
