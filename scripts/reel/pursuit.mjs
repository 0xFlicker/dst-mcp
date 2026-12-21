import { movement } from './paths.mjs';
import { gold, red, jade, ink, paper, dot, path, layer, label, swash } from './ink.mjs';

export function crowd(g, s) {
  const count = s.mobs.filter(m=>m.chasing).length;
  swash(g,47,155,340,76);
  label(g,count+' IN PURSUIT',91,208,41,red);
}

function lantern(g,x,y,pct) {
  layer(g,x,y,1,()=>{
    g.beginPath(); g.arc(0,-22,15,Math.PI,2*Math.PI); g.lineWidth=3; g.strokeStyle=paper; g.stroke();
    path(g,[-12,-19,-24,-10,-16,-8,-20,15,-13,20,-23,26,23,26,13,20,20,15,16,-8,24,-10,12,-19],gold);
    path(g,[-12,-6,12,-6,14,13,9,17,-9,17,-14,13],ink);
    path(g,[-8,13,-8,13-pct*.16,8,13-pct*.16,8,13],gold);
  });
}

function clock(t) {
  return Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0');
}

const layout=new WeakMap();
function fit(shot) {
  if(layout.has(shot)) return layout.get(shot);
  const points=shot.track.flatMap(f=>[f,...f.mobs.filter(m=>m.chasing)]);
  const xs=points.map(p=>p.x), zs=points.map(p=>p.z);
  const x0=Math.min(...xs), x1=Math.max(...xs), z0=Math.min(...zs), z1=Math.max(...zs);
  const scale=Math.min(504/(x1-x0),382/(z1-z0),14);
  const project = p=>[379+(p.x-(x0+x1)/2)*scale,477-(p.z-(z0+z1)/2)*scale];
  layout.set(shot,project);
  return project;
}

export function laps(g, shot, now, frame) {
  const start=shot.trailFrom??shot.at, t=now-start;
  const {frames,distance}=movement(shot.track,start,t);
  const enemies=frame.mobs.filter(m=>m.chasing);
  const xy=fit(shot);
  swash(g,58,181,662,621,'rgba(15,14,19,.93)');
  label(g,enemies.length+' IN PURSUIT',127,254,42,enemies.length?red:jade);
  label(g,clock(t),630,255,48,paper,'right');
  const [sx,sy]=xy(frames[0]);
  for(let x=135;x<635;x+=30) for(let y=294;y<660;y+=30) dot(g,x,y,1.5,'#3a3638');
  dot(g,sx,sy,7,ink,paper,3);
  const age = frame.t-8;
  for (const fresh of [false,true]){
    g.beginPath();
    for(let i=1;i<frames.length;i++){
      const a=frames[i-1], b=frames[i];
      if((b.t>age)!==fresh) continue;
      g.moveTo(...xy(a)); g.lineTo(...xy(b));
    }
    g.lineCap='round';
    g.strokeStyle=fresh?gold:'#917957'; g.lineWidth=fresh?5:2.6; g.stroke();
  }
  for(const m of enemies) dot(g,...xy(m),7.6,red,ink,2);
  const [x,y] = xy(frame);
  dot(g,x,y,17,null,paper,2);
  dot(g,x,y,10,gold,ink,3);
  label(g,Math.round(distance).toLocaleString('en-US')+' UNITS',124,745,50,gold);
  if(shot.speed>1) label(g,shot.speed+'×',630,745,46,paper,'right');
  else label(g,'REAL TIME',630,745,31,paper,'right','Franklin Gothic Medium');
  if(frame.lantern!==null){
    swash(g,1444,194,423,128);
    lantern(g,1518,256,frame.lantern);
    label(g,frame.lantern+'%',1562,266,54,gold);
    g.fillStyle='#66503e'; g.fillRect(1490,288,322,9);
    g.fillStyle=gold; g.fillRect(1490,288,322*frame.lantern/100,9);
  }
}
