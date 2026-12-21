import { sampleAt } from './track.mjs';
import { compare } from './paths.mjs';
import { crowd, laps } from './pursuit.mjs';
import { appetite, headSlot } from './vitals.mjs';
import { plotJunction } from './junction.mjs';
import { race, haul } from './race.mjs';
import { field } from './field.mjs';
import { duel } from './combat.mjs';
import { ink, paper, gold, red, jade, tones, clamp, ease, layer, dot, path, label, shade,
  swash, heart, steak, horn, spider } from './ink.mjs';

function tag(g, clip, color) {
  layer(g, 66, 62, 1, () => {
    swash(g,-16,-10,346,81);
    // A small sun over a rising or setting horizon.
    for (let i = 0; i < 8; i++) {
      const r = Math.PI * i / 4;
      path(g,[28+17*Math.sin(r),29+17*Math.cos(r),28+24*Math.sin(r),29+24*Math.cos(r)],null,color,2.6);
    }
    dot(g,28,29,13,color);
    label(g, 'DAY ' + clip.evidence.start.day, 66, 45, 39, paper);
    path(g, [174,8,168,52], null, '#7b6f66', 2);
    label(g, clip.tag, 186, 40, 26, color, 'left', 'Impact');
    path(g, [-1,72, 130,65, 272,68,108,69],color);
  },1,-.02);
}

function caption(g, text, time, duration) {
  const visible = ease(time / .16) * ease((duration - time) / .11);
  shade(g, 1080, 785, .74 * visible);
  layer(g, 960, 977 + (1 - visible) * 16, visible, () => {
    g.shadowColor = '#08060a'; g.shadowBlur = 8; g.shadowOffsetY = 5;
    label(g, text, 0, 0, 65, paper, 'center', 'Impact', 7);
  });
}

function loot(g, track, now, frame) {
  const got = frame.meat, color = got === 4 ? jade : gold;
  swash(g, 1402, 48, 470, 128);
  label(g,'MEAT',1448,101,35,paper);
  label(g,got + ' / 4',1448,149,45,got === 0 ? red : color);
  for (let i=0; i<4; i++) {
    const when = track.find(s => s.meat > i)?.t;
    const pop = when == null ? 0 : Math.sin(Math.PI * clamp((now-when)/.38));
    steak(g, 1596+i*68, 111-10*pop, 1 + .20*pop, got>i);
  }
}

function swarm(g, track, now, frame) {
  const n = frame.mobs.filter(m=>m.type==='spider' && m.chasing).length;
  if (n === 0 || frame.phase === 'disengage') {
    layer(g,-1363,118,1,()=>loot(g,track,now,frame),.99);
    return;
  }
  swash(g,47,164,469,132);
  label(g,n+' IN PURSUIT',92,221,38,red);
  for(let i=0;i<n;i++) spider(g,116+63*i,257+4*Math.sin(now*13+i*2),.89,red);
}

// Editorial annotation, hand placed against the crop, timed from the first
// positive web sample. It never pauses, zooms or covers Wilson.
function ring(g, elapsed, [x, y]) {
  if(elapsed < -.2 || elapsed > .82) return;
  const progress = ease((elapsed+.2)/.45);
  layer(g,x,y,ease((.82-elapsed)/.45),()=>{
    for(const [r,offset,tint] of [[1,0,ink],[.98,.08,gold],[1.09,1.61,gold]]){
      const points=[];
      for(let i=0;i<=Math.round(44*progress);i++){
        const a=i/40*Math.PI*2 + offset;
        points.push(r*117*Math.cos(a),r*(42+Math.cos(a*3)*3)*Math.sin(a));
      }
      path(g,points,null,tint,r===1?11:r<1?6:2.5);
    }
  },1,-.09);
}

// A fixed scale derived from the selected shot. Only contemporaneous samples
// and short histories are drawn. The direction of travel points to the right.
function chase(g, clip, now, frame) {
  const herd = frame.mobs.filter(m => m.type === 'beefalo');
  const count = herd.filter(m => m.chasing).length;
  const color = count > 1 ? red : jade;
  const first = clip.track[0], last = clip.track.at(-1);
  const a = Math.atan2(last.z-first.z,last.x-first.x);
  const u = p => (p.x-first.x)*Math.cos(a) + (p.z-first.z)*Math.sin(a);
  const v = p => (p.z-first.z)*Math.cos(a) - (p.x-first.x)*Math.sin(a);
  const min = -34, max = Math.max(12, u(last)+2), scale = 660/(max-min);
  const xy = p => [1130 + (u(p)-min)*scale, 210+v(p)*scale];
  swash(g, 1054, 41, 829, 242, 'rgba(19,16,22,.91)');
  label(g, count + ' IN PURSUIT', 1120, 112, 45, color);
  path(g,[1510,100,1550,98,1550,102], gold);
  path(g,[1562,89,1573,100,1562,111,1551,100], gold);
  label(g,'WILSON',1590,110,29,paper,'left','Franklin Gothic Medium');
  for(let i=0;i<=20;i++){
    const x=1126+33*i;
    path(g,[x,142,x,142+(i%5===0?9:4)],null,'#8d7866',2);
  }
  const past = clip.track.filter(s=>s.t >= now-1.35 && s.t < frame.t && s.leg===frame.leg);
  const line = (id, color) => {
    let prev;
    for(const s of [...past,frame]){
      const p = id == null ? s : s.mobs.find(m=>m.id===id);
      if(p && prev && s.t-prev.t<.65 && Math.hypot(p.x-prev.p.x,p.z-prev.p.z)<8){
        const w = clamp(1-(now-s.t)/1.5);
        layer(g,0,0,w,()=>path(g,[...xy(prev.p),...xy(p)],null,color,2+5*w));
      }
      prev = p && {p,t:s.t};
    }
  };
  line(null,gold);
  for(const m of herd) line(m.id, m.chasing?red:'#9f9aa1');
  for(const m of herd) {
    const [x,y]=xy(m);
    horn(g,x,y,.93,m.chasing?red:'#a39a94');
  }
  const [x,y]=xy(frame);
  path(g,[x-14,y-16,x+19,y,x-14,y+16,x-8,y,x-14,y-16], gold, ink,3.5);
}

function health(g, track, now, frame) {
  swash(g, 1444, 49, 423, 137);
  heart(g,1516,104,1,red);
  label(g,frame.hp + ' / 150',1560,126,58,paper);
  const before = track.find(s=>s.t>=now-.68)?.hp ?? frame.hp;
  g.fillStyle = '#65413d'; g.fillRect(1490,149,322,10);
  g.fillStyle = paper; g.fillRect(1490,149,322*before/150,10);
  g.fillStyle = red; g.fillRect(1490,149,322*frame.hp/150,10);
}

function panic(g, clip, now, frame) {
  const contact=clip.track.find(s=>s.t>=clip.at && s.web);
  if (contact && clip.mark) ring(g,now-contact.t,clip.mark);
  swash(g,1355,48,508,146);
  if (!contact || now < contact.t+.65) {
    const n = (contact && now >= contact.t ? clip.track.findLast(s=>s.t<contact.t) : frame)?.dodges ?? 0;
    label(g, 'DODGE REQUESTS', 1407, 111, 38, paper);
    label(g, n, 1804, 119, 55, red,'right');
    for(let i=0;i<12;i++){
      const x=1415+i*33;
      path(g,[x,135,x+22,135,x+14,166,x-8,166], i<n?red:'#50434a');
    }
  } else {
    const count = frame.mobs.filter(m=>m.type==='spider_dropper' && m.chasing).length;
    label(g, 'WEB TRIGGERED', 1407, 105, 39, red);
    for(let i=0;i<count;i++) spider(g,1438+i*73,149,.84,red);
  }
}

function counter(g, clip, now, frame) {
  const changes = clip.track.filter((f,i,a)=>f.phase && f.phase!==a[i-1]?.phase && f.t<=now);
  const beat=changes.findLast(f=>['evade','punish','clearance'].includes(f.phase));
  const n=frame.dodges ?? 0;
  const clear=beat?.phase==='clearance';
  const name = clear?'CLEAR':beat?.phase==='punish'?'COUNTER':beat?'DODGE':'HOLD';
  const tint=name==='DODGE'?gold:jade;
  const pulse=beat?Math.exp(-6*(now-beat.t)):0;
  swash(g,1400,49,461,135);
  label(g, name, 1448, 119, 53+3*pulse, tint);
  heart(g,1688,100,.65,red);
  label(g, frame.hp, 1808, 118, 44, paper,'right');
  for(let i=0;i<3;i++){
    const x=1452+i*122;
    const done=i<n && (i<n-1 || name!=='DODGE');
    path(g,[x,143,x+108,143,x+101,159,x-7,159],done?jade:i<n?gold:'#534a50');
  }
}

function arrival(g, clip, time) {
  shade(g,1080,669,.99);
  path(g,[955,0,964,0,966,1080,954,1080], ink);
  path(g,[959,0,962,750,959,1080], gold);
  for(const [i,shot] of [clip,clip.right].entries()){
    const x=480+960*i, color=i?jade:red;
    const s=sampleAt(shot.track,shot.at+time) ?? shot.evidence.start;
    label(g, 'DAY '+s.day,x,868,104,paper,'center','Impact',6);
    const hpX=x-201;
    heart(g,hpX,919,.71,color);
    label(g,s.hp+' HP',hpX+35,936,42,paper);
    path(g,[x-16,902,x-22,945],null,'#a69883',2.2);
    label(g,s.hunger+' HUNGER',x+14,936,42,color);
  }
  label(g, 'ANCIENT GUARDIAN    /    CHECKPOINT ARRIVALS',960,1027,28,gold,'center','Franklin Gothic Medium');
}

export function drawFrame(g, clip, time) {
  const now = clip.at + time * (clip.speed ?? 1);
  const f = sampleAt(clip.track, now);
  g.clearRect(0,0,1920,1080);
  if(clip.graphic==='compare') return compare(g,clip,time);
  if(clip.graphic==='arrival') return arrival(g,clip,time);
  if(clip.graphic==='duel') duel(g,clip,time);
  else if(clip.graphic==='field') field(g,clip,now,f);
  else if(clip.graphic==='race') race(g,clip,time);
  else if(clip.graphic==='haul') haul(g,clip,time);
  else if(clip.graphic==='junction') plotJunction(g,clip,now);
  else if(clip.tag) tag(g,clip,tones[clip.tone] ?? gold);
  const [start, end] = clip.show ?? [0,clip.seconds];
  if(f && clip.graphic && !['junction','race','haul','field','duel'].includes(clip.graphic) && time>=start && time<end){
    const alpha=clip.show ? ease((time-start)/.22)*ease((end-time)/.15) : 1;
    layer(g,0,-12*(1-alpha),alpha,()=>{
      switch (clip.graphic) {
        case 'head': headSlot(g,clip.track,now,f); break;
        case 'appetite': appetite(g,clip.track,now,f); break;
        case 'crowd': crowd(g,f); health(g,clip.track,now,f); break;
        case 'laps': laps(g,clip,now,f); health(g,clip.track,now,f); break;
        case 'chase': chase(g,clip,now,f); break;
        case 'loot': loot(g,clip.track,now,f); break;
        case 'swarm': swarm(g,clip.track,now,f); break;
        case 'health': health(g,clip.track,now,f); break;
        case 'panic': panic(g,clip,now,f); break;
        case 'counter': counter(g,clip,now,f); break;
        default: throw Error('Unknown graphic '+clip.graphic);
      }
    });
  }
  for(const [from,to,text] of clip.captions ?? [])
    if(time>=from&&time<to) caption(g,text,time-from,to-from+(to===clip.seconds ? .11 : 0));
}
