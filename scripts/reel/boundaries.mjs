// Decode by frame index, including the actual last frame. Timestamp seeks can
// land several frames before an unwanted dialog at the end of an OBS capture.
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export function edgeFrames(frames, fps, durations) {
  if (!Number.isInteger(frames) || ![30,60].includes(fps) || !durations.length)
    throw Error('Expected a 30 or 60 fps reel with a frame count.');
  const edges=[];
  let start=0;
  for (const seconds of durations) {
    const n=Math.round(seconds*fps);
    if (!Number.isFinite(n) || n<2 || Math.abs(seconds*fps-n)>.001)
      throw Error('Invalid shot duration for this frame rate.');
    edges.push(start,start+n-1);
    start+=n;
  }
  if(start!==frames) throw Error('Cut list expected '+start+' frames, found '+frames+'.');
  return edges;
}

if (process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  const [video,sheet,...receipts]=process.argv.slice(2);
  if(!video || !/\.jpg$/i.test(sheet)) throw Error('Use node scripts/reel/boundaries.mjs VIDEO.mp4 NEW.jpg [CUTS.json ...]');
  const opts={windowsHide:true};
  const info=execFileSync('ffprobe',['-v','error','-select_streams','v:0','-show_entries',
    'stream=nb_frames,avg_frame_rate','-of','json',video],opts);
  const [{nb_frames,avg_frame_rate}]=JSON.parse(info).streams;
  const [num,den]=avg_frame_rate.split('/').map(Number);
  const fps=num/den;
  if(!receipts.length && existsSync(video+'.json')) receipts.push(video+'.json');
  const durations=receipts.length ? receipts.flatMap(p=>JSON.parse(readFileSync(p,'utf8')).cuts.map(c=>c.seconds)) :
    [Number(nb_frames)/fps];
  const edges=edgeFrames(Number(nb_frames),fps,durations);
  const select=edges.map(i=>'eq(n\\,'+i+')').join('+');
  execFileSync('ffmpeg',['-nostdin','-v','error','-n','-i',video,'-vf',
    'select='+select+',scale=640:360,tile=2x'+durations.length,'-frames:v','1','-q:v','2',sheet],opts);
  if(!existsSync(sheet)) throw Error('Missing boundary sheet.');
  console.log(sheet, 'first and last frames (one-based)', edges.map(n=>n+1).join(' '));
}
