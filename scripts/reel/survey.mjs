// A recording-local survey for an unbroken opening. Never connect two sides
// of a wormhole or assume an observed station was placed by this player.
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { analyzeTrace } from '../behavior-runner.mjs';
import { clockOrigin, openingBag } from './track.mjs';

export function survey({ trace, origin, from, seconds }) {
  if (![origin,from,seconds].every(Number.isFinite) || from<0 || seconds<=0) throw Error('Invalid survey range.');
  const zero=origin+Math.round(1000*from);
  const trail=[], tiles=new Map(), rocks=new Map(), first={};
  let previous, session, elapsed=0, distance=0;
  const iso=t=>new Date(zero+Math.round(1000*t)).toISOString();
  analyzeTrace({trace,from:iso(0),to:iso(seconds),onSample(f,o,leg){
    const t=(f.t-zero)/1000;
    session ??= leg;
    if (session!==leg || f.shard!=='surface') throw Error('Select one surface attempt for this survey.');
    if (!previous && (t!==0 || f.day!==1 || o.player.prefab!=='wilson' || !o.player.controls_enabled || o.inventory.items.length))
      throw Error('Survey must begin at empty Day 1 control.');
    const bag=openingBag(o.inventory);
    for(const k of Object.keys(bag)) first[k]??=t;
    if(bag.flint>=2) first.twoFlint??=t;
    if(bag.pickaxe && bag.torch){
      first.pair??=t;
      if(bag.axe) first.kit??=t;
    }
    for (const s of o.structures??[]) {
      if(s.prefab==='researchlab') first.scienceSeen??=t;
      if(s.prefab==='researchlab2') first.alchemySeen??=t;
    }
    for (const p of o.targets??[]) {
      if (p.prefab!=='rock2' || !p.products?.includes('goldnugget')) continue;
      if (![p.x,p.z].every(Number.isFinite)) continue;
      // A rock may reenter sensing range with a different target ID.
      const x=Math.round(p.x*10)/10, z=Math.round(p.z*10)/10;
      const k=x+','+z;
      if (!rocks.has(k)) rocks.set(k,[x,z,t]);
    }
    const d=previous?Math.hypot(f.x-previous.x,f.z-previous.z):0;
    const gap=previous && (d>8 || t-previous.t>.65);
    if (!gap) distance+=d;
    const row={t,x:+f.x.toFixed(2),z:+f.z.toFixed(2),distance:Math.round(distance)};
    if (gap) row.break=true;
    trail.push(row);
    previous={t,x:f.x,z:f.z};
    elapsed=t;
    for(const p of [o.terrain,...o.map_samples??[]]) {
      if (!p?.passable || !p.terrain_type || !Number.isFinite(p.x) || !Number.isFinite(p.z)) continue;
      const x=Math.floor(p.x/4)*4+2, z=Math.floor(p.z/4)*4+2;
      const k=x+','+z;
      if (!tiles.has(k)) tiles.set(k,[x,z,p.terrain_type,t]);
    }
  }});
  if (!previous || elapsed<seconds-1) throw Error('Missing end of survey.');
  return {from,seconds,first,trail,tiles:[...tiles.values()],rocks:[...rocks.values()]};
}

if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  const {values,positionals} = parseArgs({allowPositionals:true,options:{trace:{type:'string'},source:{type:'string'}}});
  if(positionals.length!==1)throw Error('Use node scripts/reel/survey.mjs PROJECT.json [--source NAME] [--trace PATH]');
  const project=positionals[0],dir=dirname(project);
  const {sources}=JSON.parse(readFileSync(project,'utf8'));
  let count=0;
  for(const [name,src] of Object.entries(sources)){
    if(!src.survey || values.source && values.source!==name) continue;
    const result=survey({origin:clockOrigin(src,dir),from:src.from,seconds:src.seconds,trace:values.trace});
    writeFileSync(resolve(dir,src.survey),JSON.stringify(result)+'\n',{flag:'wx'});
    console.log(name, result.rocks.length,'gold-bearing locations',result.first);
    count++;
  }
  if(!count) throw Error('Choose a source with a survey file.');
}
