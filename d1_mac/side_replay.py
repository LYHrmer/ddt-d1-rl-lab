"""Record the online simulator's Q / E gait without any pose editing.

    python -m d1_mac.side_replay OUT [--html-only]
"""
import argparse
import base64
import gzip
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from PIL import Image

from d1_gpu_lab.assets import WHEEL_RADIUS
from .d435_run import digest
from .drive_server import Session
from .robust_replay import Encoder, HERE, STEP_MS
from .view3d import renderer_files

HTML,GIF = 'D1-Side.html','D1-Side.gif'
PHASES = (('Q',1,125),('release',0,60),('E',-1,125),('release',0,60))
TICKS = sum(n for _,_,n in PHASES)


def frame(encoder,session):
    """Resolve all visuals and the four wheel gaps at the same integrated pose."""
    m,d = encoder.model,encoder.data
    d.qpos[:] = session.p.d.qpos
    mj.mj_fwdPosition(m,d)
    quats = np.empty((len(encoder.ids),4))
    for j,i in enumerate(encoder.ids):
        mj.mju_mat2Quat(quats[j],d.geom_xmat[i])
    poses = np.column_stack([d.geom_xpos[encoder.ids],quats[:,[1,2,3,0]]])
    encoder.binary.extend(poses.astype('<f4').tobytes())
    rot = d.xmat[encoder.body.base_body]
    yaw = math.degrees(math.atan2(rot[3],rot[0]))
    gap = (d.geom_xpos[list(encoder.body.wheel_geoms),2]-WHEEL_RADIUS)*1000.
    speed = np.linalg.norm(session.p.d.qvel[:2])
    return dict(x_m=float(d.qpos[0]),y_m=float(d.qpos[1]),yaw_deg=yaw,
                planar_speed_mps=float(speed),gap_mm=gap.tolist())


def simulate():
    session,encoder = Session('flat',legacy=True),Encoder()
    weights = digest(session.weights)
    initial = session.p.tick
    rows,phases = [],[]
    for key,side,count in PHASES:
        start = len(rows)
        for _ in range(count):
            i = len(rows)
            now = i*STEP_MS*.001
            session.command(dict(side=side),now)
            rows.append(dict(ms=i*STEP_MS,side=side,**frame(encoder,session)))
            session.step(now)
            if session.terminal or session.p.tick!=initial+i+1:
                raise ValueError(f'Interrupted session at {now} s')
        # Store the index of the boundary sample once, at the next phase or the final stop.
        phases.append(dict(key=key,start_ms=start*STEP_MS,end_ms=len(rows)*STEP_MS))
    rows.append(dict(ms=len(rows)*STEP_MS,side=0,**frame(encoder,session)))
    for phase in phases:
        i,j = phase['start_ms']//STEP_MS,phase['end_ms']//STEP_MS
        end = rows[j]
        phase.update(x_m=end['x_m'],y_m=end['y_m'],dy_m=end['y_m']-rows[i]['y_m'],
                     yaw_deg=end['yaw_deg'],end_speed_mps=end['planar_speed_mps'])
        if phase['key']=='release':
            peak = max(r['planar_speed_mps'] for r in rows[j-10:j+1])
            phase['last_200ms_peak_speed_mps'] = peak
            if peak>.03:
                raise ValueError('Did not settle during the release')
    if digest(session.weights)!=weights:
        raise ValueError('Checkpoint changed')
    mid=phases[1]['y_m']
    metrics = dict(course=session.name,controller='Session / SideStep',weights_sha256=weights,
                   sample_ms=STEP_MS,ticks=len(rows)-1,duration_ms=rows[-1]['ms'],phases=phases,
                   left_m=mid-rows[0]['y_m'],right_m=mid-rows[-1]['y_m'],
                   final_y_m=rows[-1]['y_m'],final_x_m=rows[-1]['x_m'],
                   final_yaw_deg=rows[-1]['yaw_deg'],max_abs_yaw_deg=max(abs(r['yaw_deg']) for r in rows),
                   wheel_order=['FL','FR','RL','RR'],max_gap_mm=np.max([r['gap_mm'] for r in rows],0).tolist(),
                   terminal=session.terminal)
    return encoder,rows,metrics


def demo(out):
    enc,rows,metrics = simulate()
    meta = dict(parts=enc.parts,meshes=enc.meshes,rows=rows,radius=WHEEL_RADIUS,dt_ms=STEP_MS)
    shared = (HERE/'robust_replay.html').read_text()
    engine = shared[shared.index('async function main()'):shared.index(' const tile=')]
    engine += shared[shared.index(' const blur='):shared.index(' for(const name of courses)for(const c of')]
    js,license_text = renderer_files()
    page = ((HERE/'side_player.html').read_text().replace('__ENGINE__',engine)
            .replace('__THREE_LICENSE__',license_text.decode())
            .replace('__THREE_MODULE__',base64.b64encode(js).decode())
            .replace('__META__',json.dumps(meta,allow_nan=False,separators=(',',':')))
            .replace('__DATA__',base64.b64encode(gzip.compress(enc.binary,5,mtime=0)).decode()))
    out.mkdir(parents=True,exist_ok=True)
    (out/HTML).write_text(page)
    (out/'metrics.json').write_text(json.dumps(metrics,allow_nan=False,indent=2)+'\n')
    print(json.dumps(metrics,allow_nan=False,indent=2),flush=True)


CAPTURE = r"""
const {chromium}=require('playwright'),{pathToFileURL}=require('node:url');
const {writeFileSync}=require('node:fs'),{join}=require('node:path');
const [html,dir,...ticks]=process.argv.slice(1);
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.D1_CHROME||
   '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
   args:['--enable-unsafe-swiftshader','--disable-background-networking','--disable-extensions']});
 try{
   const p=await browser.newPage({offline:true,reducedMotion:'reduce'});
   p.on('pageerror',e=>console.error(e.message.slice(0,180)));
   await p.goto(pathToFileURL(html).href);
   await p.waitForFunction(()=>!!window.side,null,{timeout:15000});
   for(const tick of ticks){
     const png=await p.evaluate(i=>{side.seek(i);return document.getElementById('board').toDataURL().split(',')[1]},Number(tick));
     writeFileSync(join(dir,tick+'.png'),Buffer.from(png,'base64'));
   }
 }finally{await browser.close()}
})().catch(e=>{console.error(String(e.stack).slice(0,500));process.exitCode=1});
"""


def capture(out):
    # Preserve exact key transitions, including those between normal 25 fps frames.
    ticks = sorted(set(range(0,TICKS+1,2))|set(np.cumsum([n for _,_,n in PHASES])))
    durations = [(b-a)*STEP_MS for a,b in zip(ticks,ticks[1:])]+[600]
    with TemporaryDirectory() as folder:
        subprocess.run(['node','-e',CAPTURE,str(out/HTML),folder,*map(str,ticks)],check=True)
        def frame_at(tick):
            with Image.open(Path(folder)/f'{tick}.png') as image:
                return image.convert('RGB').resize((840,462),Image.Resampling.LANCZOS)
        sample = Image.new('RGB',(840,462*4))
        for i,tick in enumerate((0,86,166,238)):
            sample.paste(frame_at(tick),(0,i*462))
        palette = sample.quantize(160,dither=Image.Dither.NONE)
        frames = [frame_at(t).quantize(palette=palette,dither=Image.Dither.NONE) for t in ticks]
        frames[0].save(out/GIF,save_all=True,append_images=frames[1:],loop=0,
                       disposal=1,duration=durations,optimize=True)
    with Image.open(out/GIF) as gif:
        if gif.n_frames!=len(ticks):
            raise ValueError('Missing GIF frames')
        for i,delay in enumerate(durations):
            gif.seek(i)
            if gif.info['duration']!=delay:
                raise ValueError('GIF frame duration changed')
    print(f'{len(ticks)} frames, {(out/GIF).stat().st_size/1.e6:.2f} MB')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--html-only',action='store_true')
    args = p.parse_args()
    demo(args.out)
    if not args.html_only:
        capture(args.out)
