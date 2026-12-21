// Offline only. No client, bridge, credentials or cloud service required.
import { createRequire } from 'node:module';
import { execFileSync, spawn } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { parseArgs } from 'node:util';
import { loadEdit } from './edit.mjs';
import { drawFrame } from './graphics.mjs';

const { values, positionals } = parseArgs({ allowPositionals: true, options: {
  media:{type:'string'}, trace:{type:'string'}, out:{type:'string'}, chapter:{type:'string'},
  draft:{type:'boolean'}, check:{type:'boolean'}
}});
if (positionals.length!==1 || !values.media || !(values.out || values.check))
  throw Error('Use node scripts/reel/render.mjs EDIT.json --media VIDEO_DIR --out NEW_DIR [--draft | --check] [--chapter NAME]');
const edit = loadEdit(resolve(positionals[0]), values);
const width=values.draft?960:1920, height=width*9/16, fps=values.draft?30:60;

function filters(shot, idx, split) {
  const { zoom=1, center=[.5,.5], gamma=1, seconds, speed=1 } = shot;
  const w=split?width/2:width;
  const crop = 'crop=iw/'+(zoom*(split?2:1))+':ih/'+zoom+':iw*'+center[0]+'-ow/2:ih*'+center[1]+'-oh/2';
  // Trim AFTER rate conversion. Some FFmpeg builds repeat the last frame
  // up to the demuxer's EOF timestamp, stretching every subsequent cut.
  const video = ['setpts=(PTS-STARTPTS)/'+speed,'fps='+fps,'trim=end_frame='+Math.round(seconds*fps),'setpts=N/('+fps+'*TB)',crop,
    'scale='+w+':'+height+':flags=bicubic','setsar=1','eq=gamma='+gamma+':saturation=1.08'];
  if(speed>=8) video.push('tmix=frames=3:weights=1 2 5');
  // Lift dark detail without amplifying colour noise in near-black footage.
  if(shot.lift) video.push("format=yuv420p","lutyuv=y='val+96*(1-exp(-max(val-16,0)/10))*exp(-max(val-16,0)/74)'");
  return '['+idx+':v]'+video.join(',')+'[v'+idx+']';
}

function ffmpegArgs(chapter, out) {
  const args=['-nostdin','-hide_banner','-loglevel','error','-n','-filter_complex_threads','4'];
  const operations=[], pairs=[];
  let next=0;
  for(const clip of chapter.clips) {
    const i=next, duration=clip.seconds;
    for(const shot of clip.right?[clip,clip.right]:[clip]){
      args.push('-threads','3','-ss',String(shot.at),'-t',String((duration+.1)*(shot.speed??1)),'-i',shot.file);
      operations.push(filters(shot,next++,!!clip.right));
    }
    if(clip.right) operations.push('[v'+i+'][v'+(i+1)+']hstack=shortest=1[p'+i+']');
    let audio='['+(clip.right?i+1:i)+':a:0]';
    if (clip.bed) {
      args.push('-t',String(duration),'-i',clip.bed);
      audio='['+(next++)+':a:0]';
    }
    if(!clip.bed && (clip.graphic==='compare' || (clip.right && clip.graphic==='duel'))) {
      // Keep each pursuit audible on its own side, with a little crossfeed.
      operations.push('['+i+':a:0]pan=stereo|c0=0.94*c0|c1=0.38*c1[left'+i+']');
      operations.push(audio+'pan=stereo|c0=0.38*c0|c1=0.94*c1[right'+i+']');
      operations.push('[left'+i+'][right'+i+']amix=inputs=2:duration=shortest,volume=2dB[mix'+i+']');
      audio='[mix'+i+']';
    }
    const tempo = clip.bed?'':'atempo=2,'.repeat(Math.log2(clip.speed??1));
    operations.push(audio+'aresample=48000,'+tempo+'apad=whole_len='+Math.round(duration*48000)+',atrim=end_sample='+Math.round(duration*48000)+',asetpts=N/SR/TB,'+
      'volume='+(clip.gainDb??0)+'dB,afade=t=in:d=0.022,afade=t=out:st='+(duration-.035).toFixed(4)+':d=0.035[a'+i+']');
    pairs.push('['+(clip.right?'p':'v')+i+'][a'+i+']');
  }
  args.push('-f','rawvideo','-pix_fmt','rgba','-s',width+'x'+height,'-r','30','-i','pipe:0');
  operations.push(pairs.join('')+'concat=n='+pairs.length+':v=1:a=1[base][game]');
  operations.push('[base]['+next+':v]overlay=0:0:format=yuv420[out]');
  operations.push('[game]alimiter=limit=0.78:level=disabled[audio]');
  args.push('-filter_complex',operations.join(';'),'-map','[out]','-map','[audio]',
    '-metadata','title='+chapter.title,'-map_metadata','-1','-r',String(fps),'-t',String(chapter.duration),
    '-threads','7','-c:v','libx264','-preset',values.draft?'ultrafast':'veryfast','-crf',values.draft?'19':'16',
    '-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',out);
  return args;
}

async function render(chapter, out) {
  const { createCanvas } = createRequire(import.meta.url)('@napi-rs/canvas');
  const canvas=createCanvas(width,height), g=canvas.getContext('2d');
  g.scale(width/1920,width/1920);
  const ff = spawn('ffmpeg',ffmpegArgs(chapter,out),{windowsHide:true,stdio:['pipe','ignore','inherit']});
  const finished = new Promise((res,rej)=>{
    ff.once('error',rej);
    ff.once('close',code=>code===0?res():rej(Error('FFmpeg exited with code '+code)));
  });
  // Pipe straight-alpha pixels. Skia's raw surface has premultiplied RGB.
  function* draw(){
    for(const clip of chapter.clips){
      for(let i=0;i<Math.round(clip.seconds*30);i++) {
        drawFrame(g,clip,i/30);
        yield g.getImageData(0,0,width,height).data;
      }
    }
  }
  try { await Promise.all([finished,pipeline(draw(),ff.stdin)]); }
  catch(error) { if(ff.exitCode==null) ff.kill(); throw error; }
}

function assemble({ title, chapters }, cwd) {
  const parts = ['ffconcat version 1.0'];
  const markers = [';FFMETADATA1'];
  let start=0;
  for(const ch of chapters) {
    const end=start+Math.round(ch.duration*1000);
    parts.push('file '+ch.name+'.mp4','duration '+ch.duration.toFixed(6));
    markers.push('[CHAPTER]','TIMEBASE=1/1000','START='+start,'END='+end,
      'title='+ch.title.replace(/[\\;#=\r\n]/g,' '));
    start=end;
  }
  writeFileSync(resolve(cwd,'cuts.ffconcat'),parts.join('\n')+'\n',{flag:'wx'});
  writeFileSync(resolve(cwd,'chapters.ffmeta'),markers.join('\n')+'\n',{flag:'wx'});
  execFileSync('ffmpeg',['-nostdin','-v','error','-n','-f','concat','-safe','1','-i','cuts.ffconcat',
    '-f','ffmetadata','-i','chapters.ffmeta','-map','0:v:0','-map','0:a:0','-map_metadata','1','-map_chapters','1',
    '-metadata','title='+title,'-copyts','-c:v','copy','-af','aresample=async=1:first_pts=0,atrim=end_sample='+(start*48),
    '-c:a','aac','-b:a','192k',
    '-movflags','+faststart','highlights.mp4'],{cwd,windowsHide:true});
}

function receipt({source,at,seconds,offset,evidence,captions,graphic,right,speed,mode,encounter,peer,match}){
  const timing=match && {clock:match.clock,zero:match.zero,seconds:match.seconds,
    strikes:match.hits.length,kills:match.kills.length,wounds:match.damage.length};
  return { source, at, seconds, offset, evidence, captions, graphic, speed, mode, encounter, peer,
    timing, right:right?receipt(right):undefined };
}
if (!values.check) mkdirSync(values.out);
for(const ch of edit.chapters) {
  console.log(ch.name, ch.duration+'s', ch.clips.map(c=>c.evidence.samples).join('/'),'samples');
  if (values.check) continue;
  const out=resolve(values.out,ch.name+'.mp4');
  await render(ch,out);
  writeFileSync(out+'.json',JSON.stringify({title:ch.title,seconds:ch.duration,cuts:ch.clips.map(receipt)},null,2)+'\n',{flag:'wx'});
  console.log('Rendered',out);
}
if(!values.check && edit.chapters.length>1) assemble(edit,values.out);
