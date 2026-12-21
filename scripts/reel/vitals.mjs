import { ink, paper, gold, red, jade, label, swash, layer, path, dot, clamp, heart } from './ink.mjs';
import { meterChange } from './track.mjs';

function helmet(g) {
  g.beginPath();
  g.moveTo(-35,12);
  g.bezierCurveTo(-45,-50,44,-50,35,12);
  g.lineTo(25,13); g.lineTo(25,28); g.lineTo(15,30); g.lineTo(13,11);
  g.lineTo(-13,11); g.lineTo(-15,30); g.lineTo(-25,28); g.lineTo(-25,13);
  g.closePath(); g.fillStyle = gold; g.fill();
  g.strokeStyle=ink; g.lineWidth=4; g.stroke();
  path(g,[-9,-31,-6,-39,7,-38,10,-30,9,10,-9,10,-9,-31],paper,ink,4);
  for(const s of [-1,1]){
    dot(g,s*21,-8,3.6,ink);
    dot(g,s*26,3,3,ink);
    path(g,[s*22,16,s*2,21,0,32,s*21,26,s*22,16],null,gold,4);
  }
}

function bat(g, now) {
  for(const s of [-1,1]) {
    layer(g,0,0,1,()=>{
      g.scale(s,1);
      const flap=7*Math.sin(15*now);
      path(g,[14,-5,30,-23+flap,56,-32+flap,48,-9+flap,50,10+flap,38,7,33,19,22,14,13,22],red,ink,3);
      path(g,[18,1,49,-24+flap,39,0,42,-14+flap],ink);
    });
  }
  path(g,[-24,-37,-6,-20,7,-20,25,-36,21,-8,23,3,14,21,0,29,-14,20,-23,7,-20,-10,-24,-37],ink,red,4);
  for(const s of [-1,1]){
    path(g,[s*4,-3,s*16,-9,s*12,1,s*5,2],gold);
    path(g,[s*6,8,s*14,7,s*8,19],paper);
  }
}

function slurper(g) {
  for(let i=0;i<18;i++) {
    const a=i*Math.PI/9;
    path(g,[20*Math.cos(a-.3),20*Math.sin(a-.3),37*Math.cos(a),37*Math.sin(a),
      23*Math.cos(a+.45),23*Math.sin(a+.45)],'#c9bbef');
  }
  dot(g,0,0,26,ink,'#c9bbef',3);
  dot(g,0,-3,15,paper);
  dot(g,3,-4,9,ink);
  dot(g,6,-9,3,paper);
  path(g,[-5,16,2,14,9,28,4,39,-3,27],red);
}

// Use changes in the equipped slot. An overlapping sprite isn't evidence
// of a latch and an item in the pack isn't evidence it has been worn.
export function headSlot(g, track, now, f) {
  const isBat=f.head==='bat_boss' || f.head==='bat_boss_shadow';
  const parasite=isBat || f.head==='slurper';
  const name=isBat?'BAT':({slurper:'SLURPER',footballhat:'HELMET',other:'OTHER'})[f.head] ?? 'EMPTY';
  const last=track.findLast((v,i)=>i && v.t<=now && v.leg===f.leg &&
    (v.head!==track[i-1].head || v.spareHelmets!==track[i-1].spareHelmets));
  const pulse=last ? Math.sin(Math.PI*clamp((now-last.t)/.30)) : 0;
  const color=parasite ? red : f.head==='footballhat' ? gold : paper;
  layer(g,1582,134,1,()=>{
    swash(g,-285,-86,577,178);
    path(g,[-243,-58,-114,-61,-116,54,-235,59,-243,-58],'#29242b',color,3);
    layer(g,-178,-2,1,()=>{
      if(isBat) bat(g,now);
      if(f.head==='slurper') slurper(g);
      if(f.head==='footballhat') helmet(g);
      if(!f.head) path(g,[-23,0,21,0],null,'#96897b',4);
    },1.15+.16*pulse,-.06+.12*pulse);
    label(g,'HEAD SLOT',-90,-14,27,paper,'left','Franklin Gothic Medium');
    label(g,name,-90,43,51,color);
    path(g,[100,-47,96,47],null,'#776b66',2);
    label(g,'SPARE',175,-14,27,paper,'center','Franklin Gothic Medium');
    label(g,f.spareHelmets,175,45,58,f.spareHelmets?jade:red,'center');
  },1+.018*pulse);

  const prev=track.find(v=>v.t>=now-.64 && v.leg===f.leg);
  const hit=prev && prev.hp>f.hp;
  layer(g,48,158,1,()=>{
    swash(g,0,0,344,105);
    heart(g,61,45,hit?1.04:.89,red);
    label(g,f.hp+' HP',106,63,52,hit?red:paper);
    const bar=(hp,color)=>path(g,[43,78,43+hp*1.66,76,43+hp*1.66,85,43,88],color);
    bar(150,'#553639'); if(hit) bar(prev.hp,paper); bar(f.hp,red);
  });
}

function brain(g, color, now) {
  for (const s of [-1,1]) {
    layer(g,0,0,1,()=>{
      g.scale(s,1);
      g.beginPath(); g.moveTo(2,-20);
      g.bezierCurveTo(5,-31,18,-26,18,-19);
      g.bezierCurveTo(28,-19,31,-12,30,-6);
      g.bezierCurveTo(39,0,34,10,29,12);
      g.bezierCurveTo(28,22,19,21,16,19);
      g.bezierCurveTo(9,27,3,23,2,18);
      g.closePath();g.fillStyle=color;g.fill();
      path(g,[18,-20,14,-14,17,-9,21,-8,18,-12],ink);
      path(g,[30,-6,24,-3,20,5,24,1],ink);
      path(g,[15,19,12,12,16,6,10,9],ink);
      path(g,[2,1,10,-4,8,-10,9,-5,2,-3],ink);
    },1,Math.sin(now*6)*s*.035);
  }
}

function stomach(g) {
  g.beginPath();g.moveTo(2,-26);
  g.bezierCurveTo(-5,0,-22,-18,-26,0);
  g.bezierCurveTo(-32,21,-12,25,6,16);
  g.bezierCurveTo(17,12,19,21,19,24);
  g.lineTo(29,20);g.quadraticCurveTo(26,7,18,4);
  g.bezierCurveTo(27,-12,7,-8,13,-26);
  g.closePath(); g.fillStyle=gold; g.fill();
  path(g,[-21,4,-18,-3,-9,-6,-16,0,-18,9],paper);
}

export function meterEvents(track) {
  const events=[];
  for(let i=1;i<track.length;i++){
    const event=meterChange(track[i-1],track[i]);
    if(event) events.push(event);
  }
  return events;
}

export function appetite(g, track, now, f) {
  const events=meterEvents(track).filter(e=>e.leg===f.leg && e.t<=now);
  const last=events.at(-1);
  const since=last?now-last.t:Infinity;
  const thump=Math.sin(Math.PI*clamp(since/.34));
  const low=f.sanity<10;
  const color=low ? red : '#d8b7ff';
  layer(g,1324,43,1,()=>{
    swash(g,0,0,552,243);
    layer(g,78,62,1,()=>stomach(g),1+.08*thump);
    layer(g,78,164,1,()=>brain(g,color,now),1+.13*thump+(low ? .035*Math.sin(12*now) : 0));
    for (const [text,y,tint,current,max] of [['HUNGER',78,gold,f.hunger,150],['SANITY',181,color,f.sanity,200]]) {
      label(g,text,133,y,42,paper);
      label(g,current,474,y+2,60,tint,'right');
      const w=342;
      path(g,[134,y+14,476,y+14,472,y+28,130,y+28],'#56474c');
      if(current>0) path(g,[134,y+14,134+w*current/max,y+14,130+w*current/max,y+28,130,y+28],tint);
      for(let k=1;k<4;k++)path(g,[134+w*k/4,y+14,130+w*k/4,y+28],null,ink,3);
    }
    if(since<1.66) {
      const gain=last.sanity>0;
      const str=last.lichen ? 'LICHEN   '+last.sanity+' SANITY' :
        (gain?'+':'')+last.sanity+' SANITY';
      layer(g,277,264-11*thump,1-clamp((since-1.33)/.33),()=>{
        swash(g,-184,-37,374,78,gain?jade:red);
        label(g,str,0,14,39,ink,'center');
      },1+thump*.1,-.035);
    }
  });
}
