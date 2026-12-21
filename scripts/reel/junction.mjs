// Each pass uses its own OBS clock. Match observed positions, not the clocks
// of two unrelated save files. The terrain is a retrospective union.
import { sampleAt } from './track.mjs';
import { ink, paper, gold, red, jade, path, dot, label, layer, clamp } from './ink.mjs';

function fit(points) {
  const xs=points.map(p=>p.x), zs=points.map(p=>p.z);
  const l=Math.min(...xs), r=Math.max(...xs), b=Math.min(...zs), t=Math.max(...zs);
  return {x:(r+l)/2,z:(b+t)/2,k:Math.min(598/(r-l+8),426/(t-b+8),12)};
}

export function junction({ pin, world }, routes, tiles) {
  if (!Array.isArray(pin) || pin.length!==2 || !pin.every(Number.isFinite) ||
      !Number.isInteger(world) || routes.size<2 || routes.size>4)
    throw Error('Specify a world, junction pin [x,z] and two to four passes.');
  const [x,z]=pin, distance=p=>Math.hypot(p.x-x,p.z-z);
  const passes=Array.from(routes,([source,track])=>{
    if(!track.length) throw Error('Missing junction observations.');
    for(let i=1;i<track.length;i++){
      const p=track[i-1], q=track[i];
      if(q.leg!==p.leg || q.t-p.t>.65 || Math.hypot(p.x-q.x,p.z-q.z)>8)
        throw Error('Discontinuous junction pass in '+source);
    }
    const start=track.reduce((a,b)=>distance(a)<=distance(b)?a:b);
    if(distance(start)>1) throw Error('No pass within one unit of the junction in '+source);
    const arrival=track.find(p=>p.t>=start.t && p.guardian);
    const end=arrival ?? track.at(-1);
    const boss=arrival?.mobs.find(m=>m.type==='minotaur');
    return {source,track,start,end,boss,arrived:!!arrival};
  });
  const success=passes.filter(p=>p.arrived);
  if(!success.length) throw Error('No observed Guardian sighting after the junction.');
  const near=fit(success.flatMap(p=>p.boss?[...p.track,p.boss]:p.track));
  const far=fit(passes.flatMap(p=>p.track));
  return {world,pin:{x,z},tiles:[...tiles.values()].filter(p=>p.land),passes,near,far};
}

function timecode(t, final) {
  if(t<60) return (final?t.toFixed(1):Math.floor(t))+'s';
  const s=Math.floor(t);
  return Math.floor(s/60)+':'+String(s%60).padStart(2,'0');
}

function star(g,x,y,r,tint) {
  layer(g,x,y,1,()=>{
    for(let i=0;i<4;i++){
      g.rotate(Math.PI/2);
      path(g,[-5,0,0,-r,5,0,0,-6],tint);
    }
    dot(g,0,0,4,tint);
  });
}

function trails(g, pts, xy, width, color, dash=[]) {
  if(pts.length<2) return;
  g.lineCap='round';g.lineJoin='round';g.setLineDash(dash);
  path(g,pts.flatMap(xy),null,color,width);
  g.setLineDash([]);
}

function stone(g,x,y,side,web) {
  g.fillStyle=web?'#78676b':'#4c4947';
  g.fillRect(x-side/2,y-side/2,side+.5,side+.5);
  if(side<22) return;
  const k=side/2;
  path(g,[x-k,y+k,x-k,y-k,x+k,y-k],null,web?'#887676':'#585353',1.25);
  if(web) {
    path(g,[x-k,y-k,x+k,y+k,x,y+k,x,y-k,x+k,y-k,x-k,y+k],null,'#918085',1);
  }
}

function map(g, chart, index, t, timer) {
  const {near,far,passes}=chart, current=passes[index];
  const zoom=clamp((timer-2.5)/13);
  const q=current.arrived?0:zoom*zoom*(3-2*zoom);
  const mix=name=>near[name]*(1-q)+far[name]*q;
  const k=mix('k'), mx=mix('x'), mz=mix('z');
  const xy=p=>[360+(p.x-mx)*k,332-(p.z-mz)*k];
  g.save();
  g.beginPath();g.rect(27,88,666,495);g.clip();
  g.fillStyle='#211e24';g.fillRect(26,88,667,496);
  for(let i=0;i<22;i++) for(let j=0;j<17;j++)dot(g,30+31*i,89+31*j,1.4,'#423a3c');
  for(const p of chart.tiles) {
    const [x,y]=xy(p);
    if(x>-10 && x<730 && y>50 && y<621)stone(g,x,y,4*k,p.web);
  }
  const [px,py]=xy(chart.pin);
  const marker=sampleAt(current.track,t) ?? (t<current.start.t ? current.track[0] : current.track.at(-1));
  for(let i=0;i<=index;i++) {
    const p=passes[i];
    const active=i===index;
    const end=active ? marker.t : p.end.t;
    const pts=p.track.filter(f=>f.t>=p.start.t && f.t<=end);
    if(active && marker.t>=p.start.t) pts.push(marker);
    const color=p.arrived ? (active ? gold:'#b5b2ac') : red;
    if(active) trails(g,pts,xy,13,ink);
    trails(g,pts,xy,active?7:4.5,color,active||!p.arrived?[]:[6,10]);
    if(!active && !p.arrived) crossed(g,...xy(p.end),red);
  }
  // The outlined diamond is the common reference on all passes.
  path(g,[px,py-17,px+17,py,px,py+17,px-17,py,px,py-17],ink,paper,3);
  const [u,v]=xy(marker);
  const seen=current.arrived && t>=current.end.t;
  const color=seen ? jade : current.arrived ? gold : red;
  if(seen) {
    const mob=marker.mobs.find(m=>m.type==='minotaur') ?? current.boss;
    if(mob) {
      const [bx,by]=xy(mob);
      dot(g,bx,by,23,ink,red,3);
      path(g,[bx-16,by-11,bx-7,by-4,bx-3,by-19,bx+4,by-19,bx+8,by-4,bx+16,by-12,
        bx+13,by+5,bx+3,by+13,bx-6,by+13,bx-15,by+5],red);
    }
  }
  if(!current.arrived && t>current.end.t+.5) crossed(g,u,v,red);
  else {
    dot(g,u,v,18+7*(.5+.5*Math.sin(t*5)),null,color,2.4);
    dot(g,u,v,13,color,ink,4);dot(g,u,v,4,paper);
  }
  if(timer<5 && k>6) {
    const dir=px>440?-1:1;
    const dy=py>510?-1:1;
    path(g,[px+dir*18,py+dy*13,px+dir*54,py+dy*71,px+dir*124,py+dy*71],null,paper,2);
    label(g,'FORK',px+dir*89,py+dy*71-7,27,paper,'center','Impact',4);
  }
  g.restore();
}

function crossed(g,x,y,color) {
  dot(g,x,y,19,ink,color,2.5);
  for(const d of [-1,1]) path(g,[x-8,y+d*8,x+8,y-d*8],null,color,4);
}

export function plotJunction(g, clip, now) {
  const chart=clip.chart, {passes}=chart;
  const index=passes.findIndex(p=>p.source===clip.source), current=passes[index];
  const timer=Math.max(0,now-current.start.t);
  layer(g,46,64,1,()=>{
    path(g,[0,12,22,0,693,1,720,22,720,755,701,777,24,779,0,760,0,12],'#15141af7','#a3895e',2.5);
    path(g,[13,25,25,12,691,12,708,28,708,749,696,765,28,765,12,751,13,25],null,'#675950',1.5);
    star(g,54,50,23,gold);
    label(g,'WORLD '+chart.world+'   /   '+clip.tag,96,65,38,paper);
    const tint=current.arrived?gold:red;
    label(g,(clip.speed??1)+'×',670,66,42,tint,'right');
    map(g,chart,index,now,timer);
    path(g,[27,88,693,88,693,583,27,583,27,88],null,'#968366',2.5);
    for (const s of [-1,1])path(g,[360+s*130,619,360+s*305,619],null,'#6d5f4c',2);
    label(g,'TIME FROM FORK',360,628,27,gold,'center','Franklin Gothic Medium');
    const w=662/passes.length;
    for(const [i,p] of passes.entries()){
      const x=29+(i+.5)*w, future=i>index;
      const done=i<index || (i===index && now>=p.end.t);
      const dt=done ? p.end.t-p.start.t : timer;
      const color=done ? (p.arrived?jade:red) : future?'#847976':paper;
      label(g,'RETRY '+(i+1),x,670,26,i===index?paper:'#b2a69a','center','Franklin Gothic Medium');
      label(g,future?'—':timecode(dt,done),x,730,51,color,'center');
      if(i===index)path(g,[x-55,746,x+59,742,x+40,747,x-46,749],tint);
      if(i>0)path(g,[x-w/2,653,x-w/2,735],null,'#474041',1.8);
    }
  });
}
