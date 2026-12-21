import { ink, paper, red, jade, gold, tones, clamp, ease, path, dot, label, layer, shade, swash } from './ink.mjs';
import { sampleAt } from './track.mjs';
import { tools } from './opening.mjs';

export const clock = s => Math.floor(Math.round(s)/60)+':'+String(Math.round(s)%60).padStart(2,'0');
const face = 'Franklin Gothic Medium';
const brass = '#b68d53';
const muted = '#b6aca6';

function watch(g, elapsed, speed) {
  const a = 2*Math.PI*elapsed/60;
  layer(g,960,125,1,()=>{
    dot(g,0,0,114,ink,ink,6);
    dot(g,0,0,109,ink,brass,3);
    for(let i=0;i<60;i++) layer(g,0,0,1,()=>{
      path(g,[0,-104,0,i%5 ? -99 : -94],null,i%5 ? brass : gold,i%5?1.7:3.5);
    },1,i*Math.PI/30);
    g.beginPath();g.arc(0,0,88,-Math.PI/2,a-Math.PI/2);
    g.strokeStyle=gold;g.lineWidth=3;g.stroke();
    layer(g,0,0,1,()=>path(g,[-8,-111,8,-111,0,-81,-8,-111],gold,ink,2),1,a);
    label(g,'DAY 1',0,-39,24,gold,'center',face);
    label(g,clock(elapsed),0,22,64,paper,'center');
    label(g,speed+'×',1,62,28,gold,'center',face);
  });
}

export function icon(g, kind, x, y, size, color, time=0) {
  const hot = color!==muted;
  const shine = hot?paper:'#d2c9c0', dark=hot?'#9e603b':'#6c6163';
  layer(g,x,y,1,()=>{
    g.lineJoin='round';g.lineCap='round';
    if (kind==='flint' || kind==='goldnugget') {
      path(g,[-26,12,-8,-21,14,-28,23,1,10,17,-21,26,-26,12],color,ink,3);
      path(g,[-24,13,-8,-20,14,-28,-1,-8],shine);
      path(g,[-18,22,-2,-4,3,10,21,0,11,15],ink);
      path(g,[4,5,7,-11,14,-19,18,-2],shine);
    } else if (kind==='log') {
      path(g,[-28,-14,20,-19,28,14,-22,20,-28,-14],dark,ink,3);
      dot(g,-23,3,16,'#e6b783',ink,3);dot(g,-23,3,9,null,dark,2);dot(g,-20,3,3,dark);
      path(g,[-9,-11,14,-13,19,-8,-6,-7],color);
      path(g,[-3,4,14,1,24,5,9,5],ink);
    } else if (kind==='pigskin') {
      path(g,[-27,-12,-33,-27,-17,-24,-9,-16,7,-18,22,-27,32,-24,26,-7,20,-3,29,16,13,25,0,20,-12,25,-28,13,-19,-2,-27,-12],'#f39883',ink,3);
      dot(g,0,5,14,'#f7b49e',ink,2);
      for(const s of [-1,1]) path(g,[6*s,0,4*s,8],null,ink,4);
    } else if (kind==='twigs') {
      for(const s of [-1,1]) layer(g,0,0,1,()=>{
        path(g,[-6,30,-2,-6,-4,-17,-1,-29,4,-30,3,-9,17,-20,20,-16,4,0,1,31,-6,30],'#d49b60',ink,2.5);
        path(g,[0,-2,-3,23],null,gold,2);
      },1,s*.43);
    } else {
      path(g,[-6,36,-4,-23,7,-23,4,35,-6,36],dark,ink,3);
      path(g,[-3,-13,-1,27,1,26,2,-13],hot?'#ebbb7b':muted);
      if(kind==='axe'){
        path(g,[-12,-28,11,-24,25,-30,32,-14,26,1,12,-6,-11,-8,-12,-28],color,ink,3);
        path(g,[22,-26,27,-14,22,-3,26,-1,30,-14,25,-28],shine);
        path(g,[-7,-21,14,-20,-3,-16],shine);
      } else if(kind==='pickaxe'){
        path(g,[-34,1,-27,-17,-10,-26,6,-27,26,-21,34,-5,21,-13,5,-14,-14,-13,-34,1],color,ink,3);
        path(g,[-27,-11,-18,-21,1,-25,21,-21,4,-21,-15,-18],shine);
        path(g,[-6,-27,6,-29,7,-13,-6,-11,-6,-27],dark,ink,2.4);
      } else if(kind==='hammer'){
        path(g,[-30,-27,20,-27,29,-22,28,-6,20,-3,-30,-2,-30,-27],color,ink,3);
        path(g,[-26,-21,15,-24,23,-19,-25,-16],shine);
        path(g,[-7,-29,4,-31,8,-1,-5,0,-7,-29],dark,ink,2);
      } else if(kind==='torch'){
        const tip=hot?Math.sin(time*13)*4:0;
        path(g,[-12,-9,-17,-21,-12,-28,-10,-23,-4+tip,-40,5,-28,9,-20,14,-26,16,-14,10,-5,-12,-9],hot?'#ff7648':color,ink,3);
        path(g,[-8,-9,-5,-21,-1,-16,2,-27,9,-9],hot?gold:shine);
        path(g,[-12,-9,10,-12,9,1,-8,2,-12,-9],shine,ink,3);
        path(g,[-10,-3,9,-7],null,ink,2.4);
      }
    }
  }, size,({torch:.32,hammer:.47,pickaxe:.55,axe:.56,log:-.52})[kind]??0);
}

function laneTag(g,shot,index,elapsed,f) {
  const side=index?-1:1, x=index?1872:48;
  const color=tones[shot.tone]??(index?jade:red);
  const done=shot.splits.kit <= elapsed, nugget=f?.bag.goldnugget>0;
  const which=nugget?'goldnugget':'flint';
  const amount=f?.bag[which]??0;
  layer(g,x+side*161,94,1,()=>{
    swash(g,-170,-54,340,106);
    path(g,[-148,54,12,49,135,48,62,54,-139,57],color);
    label(g,shot.lane,0,20,56,color,'center');
  },1,-.011);
  if(done) {
    const u=ease((elapsed-shot.splits.kit)/.5);
    layer(g,x+side*159,184,u,()=>{
      swash(g,-142,-35,284,69,color);
      label(g,'KIT   '+clock(shot.splits.kit),0,16,43,ink,'center');
    },.85+.15*u,-.027);
  }
  if(f && shot.mode!=='logs'){
    layer(g,x+side*456,94,1,()=>{
      swash(g,-117,-41,234,84);
      icon(g,which,-69,0,.83,nugget?gold:amount?'#abcfdf':muted);
      label(g,amount, -20,18,48,paper,'center');
      label(g,nugget?'GOLD':'FLINT',15,12,29,nugget?gold:paper);
    });
  }
}

function slots(g,shot,elapsed,x,y,speed,f) {
  const hue=tones[shot.tone]??gold;
  tools.forEach((name,i)=>{
    const t=shot.splits[name], got=t<=elapsed, held=!!f?.bag[name];
    const pop=got ? Math.sin(Math.PI*clamp((elapsed-t)/(.4*speed))) : 0;
    layer(g,x+(i-1)*268,y-8*pop,1,()=>{
      const color=got?hue:muted;
      path(g,[-117,52,-70,48,118,49,108,53,-99,55],got?color:'#665e61');
      dot(g,-69,0,45,ink,got?color:'#8b8181',got?4:2.3);
      icon(g,name,-69,0,1.07,color,elapsed);
      label(g,name.toUpperCase(),-9,-8,28,color,'left',face,3);
      label(g,got?clock(t):'–:––',-9,37,47,got?paper:'#958986','left','Impact',3);
      if (held) {
        dot(g,-37,30,15,color,ink,2);
        path(g,[-44,29,-39,36,-29,23],null,ink,4);
      }
    },1+.13*pop);
  });
}

function splitLine(g) {
  path(g,[955,0,965,0,964,883,953,944],ink);
  path(g,[958,28,962,318,960,933],brass);
}

function line(g,x,y,kind,count,copy,accent) {
  icon(g,kind,x,y,1.34,accent);
  label(g,count,x+103,y+30,83,accent,'center','Impact',5);
  label(g,copy,x+174,y+19,48,paper,'left','Impact',4);
}

export function race(g,clip,time) {
  const speed=clip.speed??1, elapsed=clip.at-clip.trailFrom+time*speed;
  const pair=!!clip.right;
  if(pair)splitLine(g);
  shade(g,0,231,.72);shade(g,1080,654,1);shade(g,1080,880,.85);
  watch(g,elapsed,speed);
  for (const [i,shot] of (pair?[clip,clip.right]:[clip]).entries()) {
    const f=sampleAt(shot.track,shot.at+time*speed);
    laneTag(g,shot,pair?i:shot.tone==='jade'?1:0,elapsed,f);
    if (shot.mode==='logs') {
      const axes=shot.splits.axes.filter(t=>t<=elapsed).length;
      line(g,573,844,'axe',axes,axes===1?'AXE':'AXES',red);
      line(g,1035,844,'log',f?.bag.log??0,'LOGS',gold);
    } else slots(g,shot,elapsed,pair?480+960*i:960,842,speed,f);
  }
  if (clip.finish && elapsed >= Math.max(clip.splits.kit,clip.right.splits.kit)) {
    const saved=clip.splits.kit-clip.right.splits.kit;
    const p=ease((elapsed-Math.max(clip.splits.kit,clip.right.splits.kit))/(speed*.27));
    layer(g,960,983+34*(1-p),p,()=>{
      swash(g,-477,-57,954,116,gold);
      const winner=saved>0?clip.right.lane:clip.lane;
      label(g,saved ? winner+' WINS BY '+Math.round(Math.abs(saved))+'s' : 'DEAD HEAT',0,26,69,ink,'center');
    },.9+.1*p,-.009);
  }
}

export function haul(g,clip,time) {
  const elapsed=time*(clip.speed??1), now=clip.at+elapsed;
  const f=sampleAt(clip.track,now),base=sampleAt(clip.track,clip.trailFrom);
  shade(g,0,225,.67);
  swash(g,52,54,409,88);
  icon(g,'hammer',118,101,.97,gold);
  label(g,'DAY 1',185,116,40,paper);
  label(g,clip.lane,300,111,27,jade);
  shade(g,1080,690,.99);
  if(clip.mode==='hammers'){
    shade(g,1080,873,.88);
    label(g,'WHO HAD A HAMMER ON DAY ONE?',960,799,57,paper,'center','Impact',5);
    for(const [i,n] of clip.scores.entries()){
      const x=i?1093:211, color=i?jade:red;
      label(g,i?'DECEMBER':'NOVEMBER',x,895,39,color);
      const t=clamp((time-.48-i*.84)/.95);
      for(let j=0;j<clip.total;j++){
        const lit=t*clip.total>j && j<n;
        layer(g,x+45+j*89,966,1,()=>{
          dot(g,0,0,36,ink,lit?color:'#80767a',3);
          icon(g,'hammer',0,0,.84,lit?color:muted);
        },1+.1*Math.sin(Math.PI*clamp(t*clip.total-j)));
      }
      label(g,Math.min(n,Math.ceil(t*clip.total))+' / '+clip.total,x+620,901,62,paper,'right','Impact',5);
    }
  } else if (f && base) {
    const gain=(p,k)=>(p.bag[k]??0)-(base.bag[k]??0);
    const count=p=>gain(p,'pigskin')+gain(p,'twigs');
    const start=clip.track.find(p=>p.t>=clip.trailFrom && p.t<=now && count(p)>0);
    if(start){
      const last=clip.track.find(p=>p.t>=start.t && p.t<=now && count(p)===clip.goal);
      const elapsed=(last?.t??now)-start.t;
      swash(g,1338,48,356,91);
      label(g,count(f)+' DROPS',1384,109,35,paper);
      label(g,elapsed.toFixed(1)+'s',1655,111,45,last?jade:gold,'right');
    }
    for (const [k,x,copy,color] of [['pigskin',504,'PIGSKIN',gold],['twigs',1076,'TWIGS',jade]]) {
      const got=gain(f,k);
      const change=got>0 && clip.track.find(p=>p.t>=clip.trailFrom && gain(p,k)===got);
      const kick=change ? Math.sin(Math.PI*clamp((now-change.t)/.33)) : 0;
      layer(g,x,850-10*kick,1,()=>line(g,0,0,k,'+'+got,copy,color),1+.09*kick);
    }
    swash(g,1700,55,151,76);
    label(g,(clip.speed??1)+'×',1774,106,39,gold,'center');
  }
}
