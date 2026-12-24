"""Pair the D1 manual and learned rollouts at identical 20 ms timestamps.

python -m d1_mac.vector_replay OUT [--html-only]
"""
import argparse
import base64
import gzip
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

from d1_gpu_lab.assets import WHEEL_RADIUS
from . import drive_server
from .d435_run import digest
from .robust_replay import Encoder, HERE, STEP_MS
from .side_replay import frame
from .view3d import renderer_files
from .vector_policy import FILE as POLICY

HTML, GIF = 'D1-Vector.html', 'D1-Vector.gif'
# Each tuple is (key, control periods, body forward m/s, body left m/s).
REST = ('', 50, 0., 0.)
PHASES = {
    'left': (('Q', 150, 0., .18), REST),
    'return': (('Q', 125, 0., .18), ('', 60, 0., 0.), ('E', 125, 0., -.18), ('', 60, 0., 0.)),
    'diagonal': (('W + Q', 150, .6, .18), REST),
    'speed': (('W', 250, 2.2, 0.), ('', 90, 0., 0.)),
}
TITLES = {'left':'左移', 'return':'往返侧步', 'diagonal':'斜向行驶', 'slalom':'相机绕障', 'speed':'加速与制动'}
DT = STEP_MS * .001


def velocity(rows, i):
    """Position differences over up to 200 ms, projected on the mean heading."""
    v = rows[i]
    j = max(i-10, 0)
    if i == j:
        return (0., 0., 0.)
    u = rows[j]
    theta = math.radians(.5*(u['yaw'] + v['yaw']))
    c,s = math.cos(theta),math.sin(theta)
    dx,dy = v['x']-u['x'],v['y']-u['y']
    dt = (i-j)*DT
    return (dx*c+dy*s)/dt, (dy*c-dx*s)/dt, math.radians(v['yaw']-u['yaw'])/dt


class Track:
    def __init__(self, encoder):
        self.encoder = encoder
        self.pos = len(encoder.binary)
        self.rows = []
        self.first_tick = None

    def record(self, p, cmd, audit):
        if self.first_tick is None:
            self.first_tick = p.tick
        i = len(self.rows)
        if p.tick != i + self.first_tick:
            raise ValueError('Non-contiguous physics steps')
        # The encoder records the original mesh transforms by applying the
        # simulator joint configuration to the manufacturer's visual model.
        r = frame(self.encoder, SimpleNamespace(p=p))
        x,y,yaw = r['x_m'],r['y_m'],r['yaw_deg']
        distance = 0.
        if i:
            prev = self.rows[-1]
            yaw = prev['yaw'] + math.remainder(yaw-prev['yaw'], 360.)
            distance = prev['distance'] + math.hypot(x-prev['x'], y-prev['y'])
        row = dict(x=x, y=y, yaw=yaw, distance=distance,
                   request=[float(cmd[k]) for k in ('vx','vy','yaw_rate')],
                   hit=bool(audit.get('hit')), seen=bool(cmd.get('detected')))
        self.rows.append(row)
        row['velocity'] = velocity(self.rows, i)

    def finalize(self, terminal, **stats):
        first,last = self.rows[0],self.rows[-1]
        n = len(self.rows)
        if n < 2 or len(self.encoder.binary)-self.pos != n*len(self.encoder.ids)*7*4:
            raise ValueError('Incomplete pose stream')
        count = n-1
        stop = next((i for i,row in enumerate(self.rows) if row['hit']),None)
        report = dict(ticks=count, duration_s=count*DT, terminal=terminal,
                      dx_m=last['x']-first['x'], dy_m=last['y']-first['y'],
                      distance_m=last['distance'], yaw_deg=last['yaw']-first['yaw'],
                      max_abs_yaw_deg=max(abs(r['yaw']-first['yaw']) for r in self.rows),
                      peak_vx_mps=max(r['velocity'][0] for r in self.rows),
                      last_speed_mps=math.hypot(*last['velocity'][:2]),
                      hit=stop is not None, first_contact_s=None if stop is None else stop*DT, **stats)
        return dict(offset=self.pos, rows=self.rows, report=report)


def plain(encoder, name, manual):
    session = drive_server.Session('flat', legacy=manual)
    track = Track(encoder)
    track.record(session.p, dict(vx=0., vy=0., yaw_rate=0.), {})
    phases = []
    for key, ticks, vx, vy in PHASES[name]:
        speed = min(.8, vx) if manual else vx
        side = int(np.sign(vy))
        cmd = dict(speed=speed, vy=vy, yaw_rate=0., side=side)
        start = len(track.rows)-1
        for _ in range(ticks):
            now = (len(track.rows)-1)*DT
            session.command(cmd, now)
            session.step(now)
            track.record(session.p, dict(vx=speed, vy=vy, yaw_rate=0.), {})
            if session.terminal:
                break
        first,last = track.rows[start],track.rows[-1]
        phases.append(dict(key=key, start_tick=start, end_tick=len(track.rows)-1, vx=speed, vy=vy,
                           dx_m=last['x']-first['x'], dy_m=last['y']-first['y']))
        if session.terminal:
            break
    return track.finalize(session.terminal, phases=phases,
                          max_abs_dx_m=max(abs(r['x']-track.rows[0]['x']) for r in track.rows))


def paired(encoder, name):
    clips, boxes = [], None
    for manual in (False,True):
        if name == 'slalom':
            from . import vector_obstacle
            track = Track(encoder)
            status = dict(vector_obstacle.run(seed=0, manual=manual, callback=track.record))
            layout = status.pop('boxes')
            if boxes is not None and layout != boxes:
                raise ValueError('Obstacle layouts differ')
            boxes = layout
            clip = track.finalize(status.get('terminal'), slalom=status)
        else:
            clip = plain(encoder, name, manual)
        clips.append(clip)
    if not np.allclose([[c['rows'][0][k] for k in ('x','y','yaw')] for c in clips],
                       [clips[0]['rows'][0][k] for k in ('x','y','yaw')], rtol=0., atol=1.e-6):
        raise ValueError('Mismatched starts')
    return dict(id=name, title=TITLES[name], clips=clips, boxes=boxes or [],
                ticks=max(c['report']['ticks'] for c in clips))


def demo(out, names=None):
    out.mkdir(parents=True,exist_ok=True)
    weights = digest(POLICY)
    enc = Encoder()
    scenes = [paired(enc, name) for name in (names or TITLES)]
    if weights!=digest(POLICY):
        raise ValueError('Velocity checkpoint changed during playback')
    summary = dict(base_sha256=digest(drive_server.WEIGHTS),policy_sha256=weights,sample_ms=STEP_MS,cases={})
    for scene in scenes:
        new, old = [c['report'] for c in scene['clips']]
        summary['cases'][scene['id']] = dict(learned=new, manual=old, boxes=scene['boxes'])
        print(scene['id'], *(tuple(round(c[k],3) for k in ('dx_m','dy_m','max_abs_yaw_deg'))
                             for c in (new,old)),flush=True)
    meta = dict(parts=enc.parts, meshes=enc.meshes, scenes=scenes, radius=WHEEL_RADIUS, dt=STEP_MS)
    shared = (HERE/'robust_replay.html').read_text()
    engine = shared[shared.index('async function main()'):shared.index(' const tile=')]
    engine += shared[shared.index(' const blur='):shared.index(' for(const name of courses)for(const c of')]
    js,license_text = renderer_files()
    page = ((HERE/'vector_player.html').read_text().replace('__ENGINE__',engine)
            .replace('__THREE_LICENSE__',license_text.decode())
            .replace('__THREE_MODULE__',base64.b64encode(js).decode())
            .replace('__META__',json.dumps(meta,allow_nan=False,separators=(',',':')))
            .replace('__DATA__',base64.b64encode(gzip.compress(enc.binary,5,mtime=0)).decode()))
    (out/HTML).write_text(page)
    (out/'metrics.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')
    return scenes


CAPTURE = r"""
const {chromium}=require('playwright'),{pathToFileURL}=require('node:url');
const {readFileSync,writeFileSync}=require('node:fs'),{join}=require('node:path');
const [html,dir]=process.argv.slice(1);
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.D1_CHROME||
   '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
   args:['--enable-unsafe-swiftshader','--disable-background-networking','--disable-extensions']});
 try{
   const p=await browser.newPage({offline:true,reducedMotion:'reduce',viewport:{width:1320,height:960}});
   p.on('pageerror',e=>console.error(e.message.slice(0,240)));
   await p.goto(pathToFileURL(html).href);
   await p.waitForFunction(()=>!!window.vector,null,{timeout:30000});
   let course=null;
   for(const [id,tick,speed,name] of JSON.parse(readFileSync(join(dir,'index.json')))){
     if(course!==id){await p.click('#'+id);await p.evaluate(()=>vector.pause());course=id}
     const png=await p.evaluate(([tick,speed])=>{
       vector.seek(tick);
       if(speed>1){
         rect(452,14,71,34,'#2d5163',6);text(speed+'×',487,31,18,'white','center');
       }
       return document.getElementById('board').toDataURL().split(',')[1]
     },[tick,speed]);
     writeFileSync(join(dir,name+'.png'),Buffer.from(png,'base64'));
   }
 }finally{await browser.close()}
})().catch(e=>{console.error(String(e.stack).slice(0,500));process.exitCode=1});
"""


def capture(out, scenes, stills=False):
    shots, animated, delays = [], [], []
    for s in scenes:
        key,n = s['id'],s['ticks']
        lead = s['clips'][0]
        at = int(.7*n)
        if key == 'slalom':
            at = min(range(len(lead['rows'])),key=lambda i:abs(lead['rows'][i]['x']-4.60))
        shots.append([key, at, 1, key])
        if stills or key=='return':
            continue
        speed = {'left':1,'diagonal':1,'speed':2,'slalom':3}[key]
        ticks = sorted(set(range(0,n+1,speed*4)) | {n} | {c['report']['ticks'] for c in s['clips']})
        for i,tick in enumerate(ticks):
            delay = 700 if i==len(ticks)-1 else max(10,round((ticks[i+1]-tick)*STEP_MS/speed,-1))
            animated.append([key, tick, speed, 'frame'+str(len(animated))])
            delays.append(delay)
    with TemporaryDirectory() as folder:
        staging = Path(folder)
        (staging/'index.json').write_text(json.dumps(shots+animated))
        subprocess.run(['node','-e',CAPTURE,str((out/HTML).resolve()),folder],check=True)
        for *_,name in shots:
            dest = 'preview' if name=='diagonal' else name
            (out/(dest+'.png')).write_bytes((staging/(name+'.png')).read_bytes())
        if stills:
            return

        def picture(name):
            with Image.open(staging/(name+'.png')) as image:
                return image.convert('RGB').resize((900,570),Image.Resampling.LANCZOS)
        sample = Image.new('RGB',(900,570*len(shots)))
        for i,(*_,name) in enumerate(shots):
            sample.paste(picture(name),(0,i*570))
        palette = sample.quantize(192,dither=Image.Dither.NONE)
        frames = [picture(name).quantize(palette=palette,dither=Image.Dither.NONE) for *_,name in animated]
        frames[0].save(out/GIF,save_all=True,append_images=frames[1:],loop=0,disposal=1,
                       duration=delays,optimize=True)
    with Image.open(out/GIF) as g:
        if g.n_frames!=len(delays):
            raise ValueError('Missing frames')
        for i,d in enumerate(delays):
            g.seek(i)
            if g.info['duration']!=d:
                raise ValueError('Frame timing mismatch')
    print(f'{len(delays)} frames, {(out/GIF).stat().st_size/1e6:.2f} MB')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--html-only',action='store_true')
    args = p.parse_args()
    cases = demo(args.out)
    if not args.html_only:
        capture(args.out,cases)
