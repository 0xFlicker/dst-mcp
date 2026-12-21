import { ink, paper, jade, gold, tones, path, label, layer, dot, swash, shade, clamp } from './ink.mjs';
import { icon } from './race.mjs';

const font='Franklin Gothic Medium';
const median=a=>{
  const s=a.slice().sort((a,b)=>a-b), i=Math.floor(s.length/2);
  return s.length%2 ? s[i] : (s[i-1]+s[i])/2;
};

// A native attack starts before it deals damage. The cooldown, the impact
// spacing and the wait for another opening are three different measurements.
export function timing(e,window) {
  const {hits,starts,axes,changes,cooldown}=e;
  const valid = v => Array.isArray(v) && v.length===hits.length;
  if (e.clock!=='impact' || !valid(starts) || !valid(axes) || !Array.isArray(changes) ||
      !Number.isFinite(cooldown) || cooldown<=0 || hits.length<2 ||
      !Array.isArray(window) || window.length!==2 || !window.every(Number.isFinite) ||
      window[0]<=0 || window[0]>=window[1] || window[1]>e.seconds ||
      !changes.every((q,i)=>Array.isArray(q) && Number.isFinite(q[0]) && q[0]>=0 && q[0]<=e.seconds &&
        (i===0 || q[0]>changes[i-1][0]) && [0,1].includes(q[1])) ||
      !starts.every((s,i)=>Number.isFinite(s) && s<=hits[i] &&
        (!i || s>=starts[i-1]+cooldown-.001) &&
        (changes.findLast(([t])=>t<=hits[i])?.[1] ?? 0)===axes[i]))
    throw Error('Check native starts, impacts, equipped axes and cooldown.');
  const spacing=median(hits.slice(1).map((t,i)=>t-hits[i]));
  const volley=hits.map((t,i)=>({t,axe:axes[i]})).filter(a=>a.t>=window[0] && a.t<=window[1]);
  if (!volley.length || volley.length>7) throw Error('Choose a window of one to seven hits.');
  return {e,spacing,volley};
}

function row(g,trial,position,live,t,showMedian,scale) {
  const {e,volley,spacing}=trial;
  const tint=tones[e.tone], x=1146, y=311+position*160;
  const hits=volley.filter(h=>h.t<=t), first=volley[0].t;
  if (t===-Infinity) {
    label(g,e.title,x,y,43,'#948884');
    path(g,[x+1,y+68,x+577,y+68],null,'#443a36',2);
    return;
  }
  label(g,e.title,x,y,43,live?tint:paper);
  if (live && !showMedian) path(g,[x-27,y-32,x-10,y-18,x-28,y-3],tint);
  const origin=x+31, y0=y+66, last=origin+540;
  path(g,[origin-22,y0,last+1,y0],null,'#64534a',3);
  for(let i=0;i<7;i++) {
    const tick=origin+scale*e.cooldown*i;
    if (tick>last) break;
    path(g,[tick,y0-13,tick,y0+13],null,'#64534a',3);
  }
  if (live && t>=first && !showMedian) {
    const cursor=origin+Math.min(540,(t-first)*scale);
    path(g,[origin-24,y0,cursor,y0],null,tint,4);
    dot(g,cursor,y0,7,paper,ink,2);
  }
  if (showMedian) {
    label(g,spacing.toFixed(3)+'s',x+635,y,46,tint,'right');
  } else {
    label(g,hits.length+(hits.length===1?' HIT':' HITS'),x+635,y,42,tint,'right');
  }
  for(const h of hits){
    const dx=origin+(h.t-first)*scale;
    const pulse=live?Math.exp(-(t-h.t)*11):0;
    const color=e.changes.length?(h.axe?jade:gold):tint;
    layer(g,dx,y0,1,()=>{
      dot(g,0,0,34,ink,color,2.5);
      icon(g,'axe',1,-1,.73,color);
      if (e.changes.length) label(g,h.axe?'B':'A',21,24,23,paper,'center','Impact',4);
    },1+.17*pulse,-.31*pulse);
  }
}

export function cadence(g,clip,t) {
  const e=clip.match, clock=clip.summary===true;
  const deck=clip.rounds;
  const tint=tones[e.tone];
  shade(g,1080,700,.94);
  shade(g,0,225,.27);
  swash(g,45,46,628,102);
  label(g,clip.tag ?? e.title,
    354,116,54,clock?paper:tint,'center');
  swash(g,671,54,343,88);
  label(g,'CONTROLLED    /    1×',841,109,31,gold,'center',font);
  // A stationary, shared time scale keeps the spacing legible between cuts.
  path(g,[1076,96,1864,74,1841,96,1875,91,1862,347,1871,522,1862,813,1881,837,1678,838,1059,855,1074,823,1054,828,1070,713,1065,456,1078,316,1059,134,1089,137],'#151319f5');
  path(g,[1081,92,1449,79,1821,80,1488,85],gold);
  label(g,clock?'MEDIAN GAP BETWEEN HITS':'BETWEEN DODGES',1463,194,48,gold,'center');
  path(g,[1125,223,1480,218,1810,225],null,'#806950',2);
  const current=deck.findIndex(r=>r.e===e);
  const span=Math.max(...deck.map(r=>r.volley.at(-1).t-r.volley[0].t));
  const scale=540/Math.max(2.55,span);
  for(let i=0;i<deck.length;i++)
    row(g,deck[i],i,i===current,i<current || clock ? Infinity : i===current ? t : -Infinity,clock,scale);
  if (!clock) {
    const x=173,y=795;
    const k=e.starts.findLastIndex(s=>s<=t);
    const active=e.changes.findLast(([s])=>s<=t)?.[1] ?? 0;
    const p=k<0?1:clamp((t-e.starts[k])/e.cooldown);
    swash(g,76,y-77,872,145);
    dot(g,x,y-7,51,ink,'#564b46',7);
    g.beginPath(); g.arc(x,y-7,51,-Math.PI/2,Math.PI*(2*p-.5));
    g.strokeStyle=p===1?jade:gold; g.lineWidth=7; g.stroke();
    icon(g,'axe',x,y-7,1.05,active?jade:gold);
    label(g,'AXE '+(active?'B':'A'),x+81,y+11,46,paper);
    path(g,[x+239,y-47,x+229,y+31],null,'#806950',2);
    label(g,'COOLDOWN',x+269,y+5,34,paper,'left',font);
    label(g,e.cooldown.toFixed(3)+'s',x+685,y+10,46,gold,'right');
  } else {
    swash(g,104,701,812,163);
    label(g,'SAME COOLDOWN',511,764,38,gold,'center',font);
    label(g,e.cooldown.toFixed(3)+' SECONDS',510,830,65,paper,'center');
  }
  const legend=clock?e.hits.length+' HITS PER FIGHT':'EACH AXE MARKS ONE HIT';
  label(g,legend,1462,797,31,'#d7cabb','center',font);
}
