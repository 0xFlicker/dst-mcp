// Timings in an encounter are seconds from its own zero. The operator's attack
// order and the evaluator's first confirmed impact are different clocks.
import { gold, red, jade, ink, paper, tones, path, dot, swash, shade, layer, label, heart, steak, horn, spider } from './ink.mjs';
import { sampleAt } from './track.mjs';
import { icon } from './race.mjs';
import { cadence, timing } from './cadence.mjs';

const icons = { spider, beefalo:horn, tallbird:bird };
const face = 'Franklin Gothic Medium';
const grey = '#ac9e98';

function sequence(a, end) {
  return Array.isArray(a) && a.every((v,i) =>
    Number.isFinite(v) && v>=0 && v<=end && (!i || v>=a[i-1]));
}

export function matchDuel(clip, encounters) {
  const resolve = (key, source) => {
    const e = encounters?.[key];
    if (!e || (source && e.source!==source) || !e.title || !Object.hasOwn(tones,e.tone) ||
        !Object.hasOwn(icons,e.opponent) || !['order','impact'].includes(e.clock) ||
        !Number.isFinite(e.zero) || e.zero<0 || !Number.isFinite(e.seconds) || e.seconds<=0 ||
        !Number.isFinite(e.hp) || e.hp<=0 || !sequence(e.hits,e.seconds) || !e.hits.length ||
        !sequence(e.kills,e.seconds) || !Array.isArray(e.damage) ||
        !sequence(e.damage.map(d=>d?.[0]),e.seconds) ||
        !e.damage.every(d=>Array.isArray(d) && Number.isFinite(d[1]) && d[1]>=0) ||
        (e.clock==='impact' && e.hits[0]!==0)) throw Error('Check encounter evidence for '+key);
    return e;
  };
  const a = clip.match = resolve(clip.encounter,clip.source);
  if (clip.right && clip.peer) throw Error('Choose live or finished opponent footage.');
  if (clip.right || clip.peer) {
    const b = clip.right ? clip.right.match = resolve(clip.right.encounter,clip.right.source)
                         : clip.finished = resolve(clip.peer);
    const start = clip.at-a.zero;
    if (b.clock!==a.clock || b.opponent!==a.opponent ||
        (clip.right ? Math.abs(clip.right.at-b.zero-start)>.001 : start+.001<b.seconds))
      throw Error('Align matching opponents to the same fight clock. A finished lane must already be over.');
  }
  if (clip.mode==='cadence') {
    if (clip.right || clip.peer || (clip.speed??1)!==1 || !Array.isArray(clip.series) ||
        clip.series.length!==3 || new Set(clip.series).size!==3 || !clip.series.includes(clip.encounter) ||
        (clip.summary && clip.series.at(-1)!==clip.encounter))
      throw Error('Choose three real-time trials for the cadence chart.');
    clip.rounds=clip.series.map(id=>{
      const b=resolve(id);
      if (b.opponent!==a.opponent || b.cooldown!==a.cooldown || b.hits.length!==a.hits.length)
        throw Error('Use the same opponent, cooldown and hit count for cadence.');
      return timing(b,clip.window);
    });
  } else if (clip.mode==='gap') {
    for (const e of [a,clip.right?.match ?? clip.finished])
      if (!e || e.clock!=='impact' || !e.kills.length || !e.hits.some(t=>t>e.kills[0]))
        throw Error('A gap needs a confirmed hit after the first kill in each lane.');
  } else if (clip.mode==='window') {
    if (!clip.right || a.clock!=='impact' || !sequence(clip.window,Math.min(a.seconds,clip.right.match.seconds)) ||
        clip.window.length!==2 || clip.window[0]>=clip.window[1]) throw Error('Provide one shared hit window.');
  } else if (['tools','hunt'].includes(clip.mode)) {
    if (a.clock!=='order' || clip.right || clip.peer) throw Error('Use one survival recording for inventory graphics.');
  } else if (clip.mode!=null) throw Error('Unknown duel graphic mode.');
}

// Count simultaneous observed swings separately. A late sample must never move
// the timer or the counters beyond the selected encounter.
export function fightState(e,elapsed) {
  const t = Math.max(0,Math.min(elapsed,e.seconds)), byNow = s=>s<=elapsed+1e-7;
  const hits=e.hits.filter(byNow), damage=e.damage.filter(d=>byNow(d[0]));
  return { t, done:byNow(e.seconds), hits:hits.length, last:hits.at(-1),
    kills:e.kills.filter(byNow).length, hp:damage.at(-1)?.[1] ?? e.hp, wounds:damage.length };
}

function bird(g,x,y,scale,color) {
  layer(g,x,y,1,()=>{
    for(const s of [-1,1]) path(g,[s*6,5,s*9,18,s*8,26,s*16,26],null,color,3);
    path(g,[-6,-14,-12,-22,-4,-18,1,-27,6,-18,21,-21,10,-11],color);
    dot(g,0,-4,17,color,ink,2); dot(g,-2,-6,12,paper); dot(g,-4,-7,7,ink);
    dot(g,-7,-10,2.6,paper); path(g,[-9,4,1,6,-11,14,-9,4],gold,ink,2);
  },scale);
}

function plate(g,x,title,color) {
  swash(g,x-266,50,532,83);
  label(g,title,x,108,45,color,'center');
  path(g,[x-199,129,x+112,123,x+210,125,x-165,132],color);
}

function counter(g,e,s,x,y,window) {
  const tint = tones[e.tone], live = e.clock==='order';
  swash(g,x-411,y-58,822,110,'#151319ef');
  label(g,s.t.toFixed(2)+'s',x-266,y+15,53,s.done?tint:paper,'center');
  for(const dx of [-143,116]) path(g,[x+dx,y-35,x+dx-7,y+26],null,'#827269',2);
  if (window) {
    const [start,end]=window;
    const n=e.hits.filter(h=>h>=start && h<=end && h<=s.t).length;
    label(g,n,x-36,y+17,57,tint,'right');
    label(g,'HITS',x-16,y+12,35,paper);
    for(let i=0;i<n;i++){
      const left=x-106+i*27;
      path(g,[left,y+30,left+4,y+21,left+26,y+21,left+21,y+30],tint);
    }
  } else {
    const pulse=s.last===undefined || s.done ? 0 : Math.exp(-9*(s.t-s.last));
    label(g,s.hits,x-58,y+16,56+5*pulse,tint,'right');
    label(g,live?'SWINGS':'HITS',x-43,y+12,32,paper);
  }
  if (live) {
    const count=Math.min(e.kills.length,2);
    for (let j=0;j<count;j++) icons[e.opponent](g,x+174+j*60,y-6,1.12,j<s.kills?tint:grey);
    label(g,s.kills+' / '+e.kills.length,x+315,y+13,43,paper,'center');
    for(let j=0;j<Math.min(count,s.kills);j++) path(g,[x+149+j*60,y+13,x+196+j*60,y-26],null,red,5);
  } else {
    heart(g,x+177,y-3,.93,s.wounds?red:jade);
    label(g,s.hp+' HP',x+221,y+13,44,paper);
  }
  if (window) return;
  const frac=s.hits/e.hits.length;
  path(g,[x-353,y+44,x-350+700*frac,y+39,x-349+700*frac,y+45,x-350,y+49],tint);
}

function gap(g,e,t,x) {
  const from=e.kills[0], to=e.hits.find(h=>h>from);
  if(t<from) return;
  const color = tones[e.tone], y=724;
  swash(g,x-226,y-38,452,78);
  label(g,'NEXT HIT',x-168,y+11,29,paper,'left',face);
  label(g,(Math.min(t,to)-from).toFixed(2)+'s',x+155,y+15,47,t>=to?color:gold,'right');
}

function equipment(g,frame) {
  const y=818;
  const kinds=['axe','pickaxe','hammer'];
  for (const [i,kind] of kinds.entries()) {
    const x=478+i*396, active=frame.hand===kind;
    const gone=!frame.bag[kind], pct=frame.wear[kind];
    const color=gone?red:active?gold:grey;
    swash(g,x-189,y-60,378,116);
    icon(g,kind,x-118,y-4,1.14,color);
    label(g,kind.toUpperCase(),x-60,y-10,31,active?gold:paper);
    label(g,gone?'BROKEN':pct==null?'—':pct+'%',x-60,y+30,39,color);
    if(gone) path(g,[x-156,y+27,x-82,y-37],null,red,7);
    if(active) path(g,[x-160,y+54,x+146,y+46,x+106,y+55,x-137,y+59],gold);
  }
  heart(g,1560,y,.94,red);
  label(g,frame.hp+' HP',1605,y+17,48,paper,'left','Impact',5);
}

function hunt(g,e,s,frame) {
  const y=823;
  swash(g,267,y-60,582,115);
  horn(g,349,y-5,1.12,tones[e.tone]);
  label(g,s.hits,465,y+17,61,tones[e.tone],'right');
  label(g,'SWINGS',482,y+12,33,paper);
  heart(g,649,y-5,.81,jade);
  label(g,frame.hp+' HP',685,y+12,37,paper);
  swash(g,935,y-60,718,115);
  label(g,frame.meat+' MEAT',1007,y+14,45,frame.meat?gold:paper);
  for(let j=0;j<6;j++) steak(g,1222+j*65,y-6,.9,j<frame.meat);
}

export function duel(g,clip,time) {
  const speed=clip.speed ?? 1;
  const now=clip.at+time*speed, a=clip.match, t=now-a.zero;
  if (clip.mode==='cadence') return cadence(g,clip,t);
  const lab=a.clock==='impact', color=tones[a.tone];
  shade(g,1080,660,.93);
  shade(g,0,226,.36);
  if (clip.right) {
    path(g,[955,0,964,0,965,1080,954,1080],ink);
    path(g,[959,0,962,754,959,1080],gold);
  }
  if (clip.mode==='tools' || clip.mode==='hunt') {
    const frame=sampleAt(clip.track,now);
    plate(g,325,clip.tag || a.title,color);
    const bat=clip.mode==='hunt' && frame?.bag.hambat;
    plate(g,1595,clip.mode==='tools'?'TALLBIRD':bat?'HAM BAT':a.title,bat?jade:gold);
    if (bat) {
      layer(g,1458,91,1,()=>{
        path(g,[-9,2,-30,17,-25,24,1,9],paper,ink,3);
        dot(g,-29,19,6,paper); dot(g,-23,25,6,paper);
        steak(g,6,-7,.9,true);
      });
    }
    if (frame) {
      if(clip.mode==='hunt') hunt(g,a,fightState(a,t),frame);
      else equipment(g,frame);
    }
  } else {
    const lanes = clip.right ? [a,clip.right.match] :
      clip.finished ? (clip.peerLeft ? [clip.finished,a] : [a,clip.finished]) : [a];
    for(const [i,e] of lanes.entries()){
      const x=lanes.length===1?960:480+i*960;
      const state=fightState(e,t);
      if (lanes.length===2) plate(g,x,e.title,tones[e.tone]);
      else plate(g,325,e.title,tones[e.tone]);
      if (clip.finished) {
        const done=e===clip.finished || state.done;
        swash(g,x-105,136,210,56);
        label(g,done?'FINISHED':'ON SCREEN',x,174,27,done?tones[e.tone]:paper,'center',face);
      }
      counter(g,e,state,x,829,clip.mode==='window'?clip.window:null);
      if (clip.mode==='gap') gap(g,e,t,x);
    }
  }
  swash(g,771,42,378,88);
  label(g,lab?'CONTROLLED':'SURVIVAL',914,99,32,gold,'center',face);
  path(g,[1021,61,1014,109],null,'#918173',2);
  label(g,speed+'×',1070,101,39,paper,'center');
}
