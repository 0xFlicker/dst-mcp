// Find candidate takes in one continuous OBS recording. The windows include
// two seconds of lead-in and four seconds for escape, loot or recovery.
import { parseArgs } from 'node:util';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
import { clockOrigin, meterChange, recordedTrack } from './track.mjs';

export function selectMoments(samples, seconds) {
  const takes = [];
  let group = [], active = null;
  function finish(limit) {
    if (!active) return;
    const { first, last } = active;
    const start = Math.max(group[0].t, first - 2, 0);
    const end = Math.min(last + 4, limit, seconds);
    const frames = group.filter(f=>f.t>=start && f.t<=end);
    const focus = frames.filter(f=>f.t>=first && f.t<=last);
    const peak = focus.reduce((a,b)=>b.chasers.length>a.chasers.length?b:a);
    const at = Math.floor(start * 30) / 30;
    const summary = {
      at, seconds: Math.round((end-at)*30)/30, contact: first, day: focus[0].day,
      opponents: [...new Set(focus.flatMap(f=>[f.opponent,...f.chasers.map(m=>m.type)]).filter(Boolean))],
      peak: peak.chasers.length, peakAt: peak.t,
      hpLost: focus.reduce((sum,f)=>sum+f.loss,0), meatGained: focus.reduce((sum,f)=>sum+f.pickups,0),
      attachments: focus.filter(f=>f.latch).map(f=>({at:f.t,head:f.head,spares:f.spareHelmets})),
      sanityChanges: focus.filter(f=>f.change).map(f=>({
        at:f.t, delta:f.change.sanity, sanity:f.sanity, hunger:f.hunger, lichen:f.change.lichen
      })),
      sanityEmptyAt: focus.find(f=>f.empty)?.t,
      webAt: focus.find(f=>f.web)?.t, guardianAt: focus.find(f=>f.guardian)?.t,
      map: frames.some(f=>f.map)
    };
    if (summary.seconds >= .1) takes.push(summary);
    active=null;
  }
  for (const frame of samples) {
    if(frame.t<0 || frame.t>=seconds) continue;
    let prev = group.at(-1);
    if (prev && (frame.leg!==prev.leg || frame.t-prev.t>.9)) {
      finish(prev.t);
      group = [];
      prev = undefined;
    }
    if (active && frame.t-active.last>4) finish(frame.t);
    const loss = prev ? Math.max(0,prev.hp-frame.hp) : 0;
    const chasers = frame.mobs.filter(m=>m.chasing);
    const pickups = prev ? Math.max(0,frame.meat-prev.meat) : 0;
    const attached = ['bat_boss','bat_boss_shadow','slurper'].includes(frame.head);
    const latch = attached && frame.head!==prev?.head;
    const change = meterChange(prev,frame);
    const empty = prev?.sanity>0 && frame.sanity===0 && frame.t-prev.t<=.65;
    group.push({...frame,chasers,loss,pickups,latch,change,empty});
    if (chasers.length || frame.opponent || frame.phase || frame.guardian || loss || pickups || attached || change || empty) {
      active ??= {first:frame.t};
      active.last = frame.t;
    }
    if (!active && group.length>32) group=group.slice(-24);
  }
  finish(seconds);
  return takes;
}

if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const {values} = parseArgs({options:{
    trace:{type:'string'},clock:{type:'string'},start:{type:'string'},seconds:{type:'string'}
  }});
  const duration=Number(values.seconds);
  if(!Number.isFinite(duration) || duration<=0) throw Error('Pass --seconds for the recording length.');
  const origin=clockOrigin(values,process.cwd());
  const track=recordedTrack({trace:values.trace,origin,from:0,duration});
  console.log(JSON.stringify(selectMoments(track,duration),null,2));
}
