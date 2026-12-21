import { ink, paper, red, jade, gold, tones, clamp, path, dot, label, layer, shade, swash } from './ink.mjs';
import { icon, clock } from './race.mjs';

const font='Franklin Gothic Medium';
const land={GRASS:'#485641',FOREST:'#21443b',DIRT:'#876651',SAVANNA:'#897344',MARSH:'#644359',
  ROCKY:'#56505a',DECIDUOUS:'#874832',ROAD:'#978872',WOODFLOOR:'#886455',DESERT_DIRT:'#776848'};
const brass='#b08852';
const radius=(a,b)=>Math.hypot(a.x-b.x,a.z-b.z);

export function measureLoop(trail,from,to) {
  const a=trail.findIndex(f=>f.t>=from), b=trail.findIndex(f=>f.t>=to);
  if(a<0 || b<=a || trail[a].t!==from || trail[b].t!==to)
    throw Error('Choose observed endpoints for the loop.');
  let distance=0;
  for(let j=a+1;j<=b;j++){
    const x=trail[j],y=trail[j-1];
    if(x.break || x.t-y.t>.65 || x.t<=y.t || radius(x,y)>8) throw Error('Discontinuous loop.');
    distance+=radius(x,y);
  }
  return {a:trail[a],b:trail[b],distance,displacement:radius(trail[a],trail[b])};
}

// Use a fixed retrospective viewport. Reveal tiles, distinct deposits and
// measured segments only when they have actually been observed.
export function prepareChart({trail,rocks,tiles},[start,end],loop) {
  const route=trail.filter(f=>f.t>=start && f.t<=end);
  if(!route.length)throw Error('No route in field map.');
  let l=Infinity,b=Infinity,r=-Infinity,t=-Infinity;
  function include(x,z){l=Math.min(x,l);r=Math.max(x,r);t=Math.max(z,t);b=Math.min(z,b)}
  for(const p of route)include(p.x,p.z);
  for(const [x,z,s] of rocks)if(s<=end)include(x,z);
  const scale=Math.min(525/(r-l+38),452/(t-b+37));
  const place=(x,z)=>[366+(x-(r+l)/2)*scale,497-(z-(t+b)/2)*scale];
  const ground=tiles.map(([x,z,k,at])=>[...place(x-2,z+2),land[k]??'#40464b',at])
    .filter(([x,y])=>x>49 && x<660 && y>224 && y<754);
  const deposits=rocks.map(([x,z,at])=>[...place(x,z),at]);
  const segments=route.map(p=>({...p,xy:place(p.x,p.z)}));
  const pin=loop && measureLoop(trail,...loop);
  return {place,scale,ground,deposits,segments,pin};
}

function star(g,x,y,r,color) {
  layer(g,x,y,1,()=>path(g,[0,-r,r*.24,-r*.24,r*.83,0,r*.24,r*.24,0,r,-r*.24,r*.24,-r*.83,0,-r*.24,-r*.24,0,-r],color,ink,2.5));
}

function map(g,clip,elapsed,frame,hue) {
  const {route,first}=clip.field;
  const {ground,segments,scale,place,deposits,pin}=clip.chart;
  const quarry=clip.mode==='quarry';
  const found=deposits.filter(p=>p[2]<=elapsed);
  const complete=pin && elapsed>=pin.b.t;
  const reached=first.goldnugget<=elapsed;
  const shown=segments.filter(p=>p.t<=elapsed);
  const p=shown.at(-1);
  const focus=pin && elapsed>=pin.a.t;
  const angle=elapsed/(clip.speed??1)*6.4;
  path(g,[56,190,673,177,662,785,646,830,61,823,69,384,52,379,56,190],'rgba(17,15,23,.91)',ink,3);
  path(g,[76,265,656,257,536,264,70,268],brass);
  path(g,[64,753,650,744,532,751,72,757],brass);
  const heading=quarry?'GOLD BOULDERS':pin?'THE GRASSLAND LOOP':'FROM THE WORMHOLE';
  label(g,heading,99,244,43,quarry?gold:paper);
  if (quarry)label(g,found.length,631,244,58,gold,'right');
  g.save();g.beginPath();g.rect(74,271,580,470);g.clip();
  for (let i=0;i<10;i++){
    path(g,[93+i*61,276,93+i*61,740],null,'#28252e',1);
    path(g,[75,276+i*61,650,276+i*61],null,'#28252e',1);
  }
  // The bar follows the map scale when an edit changes the viewport.
  const units=scale<1.5?80:32, end=106+scale*units;
  path(g,[106,305,106,313,end,313,end,305],null,brass,3);
  label(g,units+' UNITS',105,342,21,'#e0cfac','left',font);
  for(const [x,y,color,at] of ground) if(at<=elapsed){
    g.fillStyle=color;g.fillRect(x,y,4*scale+.65,4*scale+.65);
  }
  g.lineCap='round';g.lineJoin='round';
  for(const [color,width] of [[ink,9],[hue,4.9]]) {
    g.beginPath();
    for (let j=0;j<shown.length;j++) {
      const q=shown[j];
      if(!j || q.break)g.moveTo(...q.xy); else g.lineTo(...q.xy);
    }
    g.strokeStyle=color;g.lineWidth=width;g.stroke();
  }
  if (quarry && first.pickaxe<=elapsed) {
    const craft=route.trail.find(f=>f.t>=first.pickaxe);
    const [a,b]=place(craft.x,craft.z);
    const target=found.reduce((u,v)=>Math.hypot(a-v[0],b-v[1])<Math.hypot(a-u[0],b-u[1])?v:u);
    g.setLineDash([9,7]);
    path(g,[a,b,...target.slice(0,2)],null,paper,3.2);
    g.setLineDash([]);
    dot(g,a,b,9,paper,ink,3);
  }
  for(const [x,y,t] of found){
    const age=clamp((elapsed-t)/(.32*(clip.speed??1)));
    if (age<1) dot(g,x,y,12+age*14,null,gold,2.6*(1-age));
    path(g,[x,y-9,x+8,y-2,x+5,y+6,x-5,y+7,x-8,y-2,x,y-9],gold,ink,2);
    dot(g,x-1,y-3,2.5,paper);
  }
  if(reached) {
    const q=route.trail.find(p=>p.t>=first.goldnugget);
    star(g,...place(q.x,q.z),24,gold);
  }
  if(focus){
    const [x,y]=place(pin.a.x,pin.a.z);
    dot(g,x,y,17,null,ink,6);dot(g,x,y,17,null,gold,3.2);
    path(g,[x,y-18,x,y-51,x+33,y-42,x,y-33],gold,ink,3);
    if(complete)dot(g,x,y,24+3*Math.sin(angle),null,gold,2.8);
  }
  if(p){
    const pos=frame && elapsed<=segments.at(-1).t ? place(frame.x,frame.z):p.xy;
    dot(g,...pos,13+2*Math.sin(angle),null,paper,2.4);
    dot(g,...pos,8,paper,ink,3.5);
  }
  g.restore();
  let msg='';
  if(quarry){
    msg=frame?.bag.pickaxe?'PICKAXE   '+clock(first.pickaxe):'NO PICKAXE';
    icon(g,'pickaxe',127,788,.87,frame?.bag.pickaxe?jade:red);
    label(g,msg,174,803,36,frame?.bag.pickaxe?jade:red);
    label(g,(frame?.bag.goldnugget??0)+' GOLD',624,802,36,paper,'right');
  }else {
    if(pin)msg=complete?Math.round(pin.distance)+' WALKED     /     '+pin.displacement.toFixed(2)+' AWAY':
      focus&&p?Math.max(0,p.distance-pin.a.distance)+' UNITS WALKED':'WATCH THE FLAG';
    else msg=reached?'GOLD AT '+clock(first.goldnugget):found.length?found.length+' GOLD BOULDERS':'LOOKING FOR GOLD';
    label(g,msg,364,801,33,complete||reached?gold:paper,'center');
  }
}

function title(g,clip,elapsed,frame,hue) {
  const name=clip.field.title;
  swash(g,43,48,Math.max(420,302+name.length*17),104);
  label(g,'DAY '+(frame?.day??clip.evidence.start.day),102,117,46,paper);
  path(g,[252,70,244,126],null,'#76614c',2.4);
  label(g,name,274,111,34,hue);
  swash(g,1478,48,384,105);
  label(g,clock(elapsed),1657,120,57,paper,'right');
  path(g,[1692,69,1684,129],null,brass,2.7);
  label(g,(clip.speed??1)+'×',1755,113,38,gold,'center');
}

function supply(g,kind,x,y,text,color) {
  layer(g,x,y,1,()=>{
    swash(g,-163,-56,326,112);
    icon(g,kind,-94,-1,1.07,color);
    label(g,text,-38,16,40,color,'left','Impact');
  });
}

function station(g,clip,elapsed,hue) {
  const {first}=clip.field;
  const phase=elapsed>=first.engine?'engine':elapsed>=first.engineBuffer?'engineBuffer':
    elapsed>=first.science?'science':elapsed>=first.scienceBuffer?'scienceBuffer':'travel';
  shade(g,1080,631,.96);
  if (clip.board){
    const m=clip.board;
    for(let i=0;i<m.length;i++){
      const q=m[i], reached=q.at==null||elapsed>=q.at, color=tones[q.tone]??gold;
      const left=960+(i-(m.length-1)/2)*492;
      label(g,q.name,left,785,35,color,'center',font,5);
      label(g,reached?clock(q.seconds):'–:––',left,871,89,reached?paper:'#b6a99d','center','Impact',6);
      path(g,[left-191,892,left+189,887,left+156,894,left-183,897],reached?color:'#7a7069');
    }
    return;
  }
  const captions={travel:'GATHERING MATERIALS',scienceBuffer:'SCIENCE MACHINE   /   PREBUILT',science:'FIRST SCIENCE MACHINE',
    engineBuffer:'ALCHEMY ENGINE   /   PREBUILT',engine:'ALCHEMY ENGINE   /   PLACED'};
  const labelText=captions[phase];
  if (clip.stopwatch && first.science<=elapsed){
    const end=phase==='engine', d=Math.min(first.engine,elapsed)-first.science;
    swash(g,58,224,474,217);
    label(g,'SCIENCE TO ALCHEMY',291,291,32,gold,'center',font);
    label(g,d.toFixed(1)+'s',288,404,111,end?jade:paper,'center');
    for(const [j,[t,name]] of (clip.crafts??[]).entries()){
      if(elapsed<t)break;
      const age=clamp((elapsed-t)/.2);
      layer(g,67-24*(1-age),450+j*56,age,()=>{
        swash(g,-9,-4,474,58);
        path(g,[27,21,36,30,53,11],null,jade,5);
        label(g,name,79,37,32,paper);
      });
    }
  }
  if(phase!=='travel'){
    const age=clamp((elapsed-first[phase])/(clip.speed??1)/.39);
    const k=phase==='engine'?jade:hue;
    layer(g,960,853,1,()=>{
      const width=810;
      swash(g,-width/2,-62,width,120,ink);
      label(g,labelText,-332,14,39,k);
      label(g,clock(first[phase]),337,21,54,paper,'right');
    },1+.063*Math.sin(age*Math.PI));
  }
}

export function field(g,clip,now,frame) {
  const {zero,tone,first}=clip.field, elapsed=now-zero;
  const hue=tones[tone]??gold;
  shade(g,0,231,.54);
  title(g,clip,elapsed,frame,hue);
  if (clip.mode==='lab')return station(g,clip,elapsed,hue);
  if (clip.chart) map(g,clip,elapsed,frame,hue);
  if(!frame)return;
  const {bag}=frame;
  if (clip.mode==='supplies') {
    const x=960;
    shade(g,1080,674,1);
    supply(g,'flint',x-365,835,(bag.flint??0)+' FLINT',paper);
    supply(g,'twigs',x,835,(bag.twigs??0)+' TWIGS',bag.twigs?paper:red);
    if (bag.torch) supply(g,'torch',x+365,835,'TORCH',gold);
    else supply(g,'pickaxe',x+365,835,bag.pickaxe?'READY':bag.flint>=2&&bag.twigs>=2?'CAN BUILD':'WAITING',bag.pickaxe?jade:gold);
  } else if(clip.mode==='quarry') {
    const s=bag.pickaxe?'PICKAXE':(bag.twigs??0)+' TWIGS';
    supply(g,bag.pickaxe?'pickaxe':'twigs',1669,826,s,bag.pickaxe?jade:red);
    if (!bag.pickaxe)supply(g,'flint',1330,826,(bag.flint??0)+' FLINT',paper);
  } else if (clip.mode==='walk') {
    if(bag.pickaxe)supply(g,'pickaxe',1669,821,clock(first.pickaxe),jade);
    if(elapsed>=first.goldnugget)supply(g,'goldnugget',1322,821,clock(first.goldnugget),gold);
  }
}
