import { sampleAt } from './track.mjs';
import { gold, paper, red, jade, ink, dot, layer, path, label, shade, spider, swash } from './ink.mjs';

// Both sides are aligned to an editor's cue. Never connect two different
// junctions, or turn a telemetry gap into an apparent sprint.
export function movement(track, at, seconds) {
  const points = track.filter(f=>f.t>=at && f.t<at+seconds);
  const first = sampleAt(track,at), last = sampleAt(track,at+seconds);
  if (!first || !last) throw Error('Missing movement data at an edit boundary.');
  const frames = [first,...points.filter(f=>f.t>at),last];
  let distance = 0;
  for (let i=1;i<frames.length;i++) {
    const a=frames[i-1], b=frames[i], step=Math.hypot(b.x-a.x,b.z-a.z);
    if (a.leg!==b.leg || b.t-a.t>.65 || step>8) throw Error('Discontinuous movement in a trail shot.');
    distance+=step;
  }
  return { frames, distance };
}

const geometry = new WeakMap();
function projection(clip) {
  if (geometry.has(clip)) return geometry.get(clip);
  const bounds=[clip,clip.right].map(shot=>{
    const { frames }=movement(shot.track,shot.at,shot.seconds);
    const points=frames.flatMap(s=>[s,...s.mobs.filter(m=>m.chasing)]);
    const xs=points.map(p=>p.x), zs=points.map(p=>p.z);
    const left=Math.min(...xs), top=Math.min(...zs);
    const w=Math.max(...xs)-left, h=Math.max(...zs)-top;
    return {cx:left+w/2,cz:top+h/2,scale:Math.min(18,480/w,230/h)};
  });
  const scale=Math.min(...bounds.map(b=>b.scale));
  const result=bounds.map(b=>p=>[300+(p.x-b.cx)*scale,899+(p.z-b.cz)*scale]);
  geometry.set(clip,result);
  return result;
}

function eyes(g,x,y) {
  layer(g,x,y,1,()=>{
    dot(g,0,0,17,ink,paper,1.6);
    path(g,[-14,-6,-3,-1,-5,2,-10,1],paper);
    path(g,[14,-6,3,-1,5,2,10,1],paper);
  });
}

function plot(g, shot, xy, time, accent) {
  const {frames,distance}=movement(shot.track,shot.at,time);
  const now=frames.at(-1), enemies=now.mobs.filter(m=>m.chasing);
  const droppers=enemies.filter(m=>m.type==='spider_dropper').length;
  const web=frames.find(p=>p.web);
  const start=xy(frames[0]);
  for(let i=0;i<=20;i++)for(let j=0;j<10;j++)
    dot(g,51+i*25,785+j*25,1.4,'#423b40');
  for(let i=1;i<frames.length;i++){
    const a=frames[i-1], b=frames[i];
    path(g,[...xy(a),...xy(b)],null,accent,6);
    for(const m of b.mobs){
      if(!m.chasing) continue;
      const old=a.mobs.find(k=>k.id===m.id);
      if(!old || Math.hypot(m.x-old.x,m.z-old.z)>6) continue;
      if(now.t-b.t<1.5) path(g,[...xy(old),...xy(m)],null,'#8a8484',2);
    }
  }
  dot(g,...start,7,ink,accent,3);
  if(web){
    const [x,y]=xy(web);
    for(const k of [-1,1])path(g,[x-10,y-k*10,x+10,y+k*10],null,paper,4);
  }
  for(const m of enemies) {
    const [x,y]=xy(m);
    if(m.type==='spider_dropper') spider(g,x,y,.58,paper);
    else eyes(g,x,y);
  }
  const [x,y]=xy(now);
  dot(g,x,y,17+2*Math.sin(time*8),null,accent,1.5);
  dot(g,x,y,11,accent,ink,3);
  path(g,[584,786,578,1019],null,'#524444',2);
  label(g,'WILSON',752,809,29,paper,'center','Franklin Gothic Medium');
  label(g,Math.round(distance)+'',750,925,120,accent,'center');
  label(g,'UNITS MOVED',752,972,30,paper,'center','Franklin Gothic Medium');
  const [state, color] = droppers ? [droppers+' SPIDERS',red]
    : now.phase==='clearance' || frames.some(p=>p.phase==='clearance') ? ['CLEAR',jade]
    : ['SHADOW',paper];
  layer(g,accent===gold?405:0,0,1,()=>{
    swash(g,48,46,459,84);
    label(g,shot.tag,84,102,36,accent);
    path(g,[227,63,219,110],null,'#8b7971',2);
    label(g,state,249,103,37,color);
  });
}

export function compare(g, clip, time) {
  const project=projection(clip);
  shade(g,758,647,.9);
  path(g,[0,742,710,737,1920,744,1920,1080,0,1080], '#101015');
  for(const [i,shot] of [clip,clip.right].entries()) {
    const accent=i===0?red:gold;
    layer(g, i*960,0,1,()=>{
      plot(g,shot,project[i],time,accent);
      path(g,[0,740,960,741],null,'#554748',3);
      path(g,[0,740,960*time/clip.seconds,741],null,accent,5);
    });
  }
  path(g,[956,0,965,0,962,1080,957,1080],'#332c2e');
  path(g,[960,130,961,610,959,1080], '#826e58');
  swash(g,808,46,304,84);
  label(g,'+'+time.toFixed(1)+' SEC',960,106,45,paper,'center');
}
