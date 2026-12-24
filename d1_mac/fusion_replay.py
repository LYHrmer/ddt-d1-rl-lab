"""Pair D1 rollouts on the same mixed course at identical 20 ms timestamps.

python -m d1_mac.fusion_replay OUT [--seed 0] [--rise-mm 50] [--html-only]
"""
import argparse
import base64
import gzip
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from . import vector_replay as view
from .d435_run import digest
from .fusion_policy import FILE
from .fusion_world import GOAL, course
from .robust_replay import Encoder, HERE, STEP_MS
from .view3d import renderer_files

HTML, GIF = 'D1-Fusion.html', 'D1-Fusion.gif'


class Observer(view.Track):
    """Record only at completed control boundaries. No observations flow back."""

    def __init__(self, encoder):
        super().__init__(encoder)
        self.geometry = None

    def record(self, session, cmd, audit):
        p = session.p
        if not self.rows:
            world = session.world
            self.geometry = dict(profile=world.profile,boxes=world.boxes,edges=world.edges,
                                 width=session.width,goal=getattr(world,'goal',GOAL))
        loads = [float(audit[k]) for k in ('front_n','rear_n')] if self.rows else [None,None]
        if self.rows and (not np.isfinite(loads).all() or min(loads)<0.):
            raise ValueError('Invalid wheel loads')
        super().record(p, cmd, audit)
        self.rows[-1].update(z=float(p.d.qpos[2]),load=loads,step=int(audit.get('crossed',0)),
                             active=int(audit.get('active',0)),stage=cmd.get('stage',''))


def markers(lead,boxes,edges):
    """Use observed positions from this layout; never fabricate missed milestones."""
    events = {0:'起点'}
    rows = lead['rows']
    seen = next((i for i,row in enumerate(rows) if i and row['seen']),None)
    if seen is not None:
        events[seen] = '相机发现'
    for index,b in enumerate(boxes):
        first = next((i for i,row in enumerate(rows) if row['x']>=b['x']-.42),None)
        if first is not None:
            events[first] = '绕障 '+str(index+1)
    for label,x in [('碎路',10.96),('坡道',12.40),('首阶',edges[0][0]-.22),('末阶',edges[-1][0]-.16)]:
        first = next((i for i,row in enumerate(rows) if row['x']>=x),None)
        if first is not None:
            events[first] = label
    return [dict(tick=t,name=label) for t,label in sorted(events.items())]


def record_pair(enc,seed,rise_mm,arms,observer_class=Observer,*,world=None):
    """Both policy configurations must occupy the same world at the same time."""
    from . import fusion_audit
    clips = []
    geometry = None
    if world is None:
        world = course(seed,rise=rise_mm/1000.)
    for arm in arms:
        observer = observer_class(enc)
        result = fusion_audit.run(seed=seed,callback=observer.record,world=world,**arm)
        if geometry is not None and geometry!=observer.geometry:
            raise ValueError('Different physical layouts')
        geometry = observer.geometry
        clip = observer.finalize(result['terminal'],audit=result)
        clip['success'] = bool(result['passed'])
        clips.append(clip)
    stride = len(enc.ids)*7*4
    a,b = (c['offset'] for c in clips)
    if enc.binary[a:a+stride]!=enc.binary[b:b+stride]:
        raise ValueError('Initial 3D poses differ')
    return dict(**geometry,seed=seed,clips=clips,ticks=max(c['report']['ticks'] for c in clips),
                events=markers(clips[0],geometry['boxes'],geometry['edges']))


def paired(enc,seed,rise_mm=50):
    # Retain the historical comparison even after the default controller changes.
    scene = record_pair(enc,seed,rise_mm,({'baseline':True},{'previous':True}))
    scene['comparison'] = ('两车持续收到 W 键的 2.2 m/s 请求。本轮按感知结果减速、绕障和切换地形控制。'
                           '上轮沿用原绕障模式，纵向指令上限为 0.48 m/s。这里比较两套完整驾驶系统。')
    return scene


def demo(out,seed=0,rise_mm=50):
    enc = Encoder()
    def hashes():
        return dict(fusion_sha256=digest(FILE),vector_sha256=digest(view.POLICY),
                    terrain_sha256=digest(view.drive_server.WEIGHTS))
    checkpoints = hashes()
    scene = paired(enc,seed,rise_mm)
    if checkpoints!=hashes():
        raise ValueError('Policy changed during comparison')
    return export(out,enc,scene,checkpoints)


def export(out,enc,scene,checkpoints,html=HTML,*,metrics='metrics.json'):
    stats = {k:c['report'] for k,c in zip(('current','previous'),scene['clips'],strict=True)}
    for k,r in stats.items():
        print(k,r['terminal'],round(r['duration_s'],2),round(r['dx_m'],3),flush=True)
    summary = dict(**checkpoints,sample_ms=STEP_MS,seed=scene['seed'],goal_m=scene['goal'],request_mps=2.2,
                   rise_m=scene.get('rise_m',scene['edges'][0][1]),comparison=scene['comparison'],
                   peak_vx_definition='Body forward speed averaged over up to 200 ms. Audit uses instantaneous world vx.',
                   events=scene['events'],**stats)
    if 'segments' in scene:
        summary.update(segments=scene['segments'],width_m=scene['width'],course=scene['course'])
    meta = dict(**scene,parts=enc.parts,meshes=enc.meshes,radius=view.WHEEL_RADIUS,dt=STEP_MS)
    shared = (HERE/'robust_replay.html').read_text()
    engine = shared[shared.index('async function main()'):shared.index(' const tile=')]
    engine += shared[shared.index(' const blur='):shared.index(' for(const name of courses)for(const c of')]
    js,license_text = renderer_files()
    page = ((HERE/'fusion_player.html').read_text().replace('__ENGINE__',engine)
            .replace('__THREE_LICENSE__',license_text.decode())
            .replace('__THREE_MODULE__',base64.b64encode(js).decode())
            .replace('__META__',json.dumps(meta,allow_nan=False,separators=(',',':')))
            .replace('__DATA__',base64.b64encode(gzip.compress(enc.binary,5,mtime=0)).decode()))
    out.mkdir(exist_ok=True,parents=True)
    (out/html).write_text(page)
    (out/metrics).write_text(json.dumps(summary,allow_nan=False,ensure_ascii=False,indent=2)+'\n')
    return scene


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
   await p.waitForFunction(()=>!!window.fusion,null,{timeout:30000});
   for(const [tick,speed,name] of JSON.parse(readFileSync(join(dir,'index.json')))){
     const png=await p.evaluate(([tick,speed])=>{
       fusion.seek(tick);
       if(speed){
         rect(518,14,74,34,'#2d5163',6);text(speed+'×',555,31,19,'white','center');
       }
       return document.getElementById('board').toDataURL().split(',')[1]
     },[tick,speed]);
     writeFileSync(join(dir,name+'.png'),Buffer.from(png,'base64'));
   }
 }finally{await browser.close()}
})().catch(e=>{console.error(String(e.stack).slice(0,500));process.exitCode=1});
"""


def schedule(scene):
    events = {e['name']:e['tick'] for e in scene['events']}
    last = scene['ticks']
    stops = {c['report']['ticks'] for c in scene['clips']}
    # Same clock for both vehicles. Slow the shared clock near stair crossings.
    ticks = set(range(0,last,16)) | set(events.values()) | stops
    if 'realtime' in scene:
        first,final = scene['realtime']
        ticks.update(range(first,final+1,4))
        ticks.add(final)
    else:
        for c in scene['clips']:
            for j,r in enumerate(c['rows']):
                if scene['edges'][0][0]-.6 < r['x'] < scene['edges'][-1][0]+.5 and j%8==0:
                    ticks.add(j)
    ordered = sorted(ticks)
    frames,delays = [],[]
    for index,t in enumerate(ordered):
        if 'realtime' in scene:
            speed = 1 if first<=t<final else 4
        else:
            near = any(scene['edges'][0][0]-.6<c['rows'][t]['x']<scene['edges'][-1][0]+.5
                       for c in scene['clips'] if t<len(c['rows']))
            speed = 2 if near else 4
        frames.append([t,speed,'f'+str(t)])
        delay = 1000 if t==last else max(10,round((ordered[index+1]-t)*STEP_MS/speed,-1))
        delays.append(delay)
    return frames,delays


def capture(out,scene,stills=False,*,html=HTML,gif=GIF):
    events = {e['name']:e['tick'] for e in scene['events']}
    end = scene['ticks']
    lead = scene['clips'][0]['rows']
    stair = min(range(len(lead)),key=lambda i:abs(lead[i]['x']-scene['edges'][1][0]))
    shots = [[events.get('绕障 2',events.get('绕障 1',end//4)),0,'preview'],
             [events.get('坡道',end//2),0,'ramp'],[stair,0,'stairs'],[end,0,'result']]
    shots.extend([tick,0,name] for name,tick in scene.get('stills',{}).items())
    animated,delays = schedule(scene)
    with TemporaryDirectory() as folder:
        staging = Path(folder)
        (staging/'index.json').write_text(json.dumps(shots+([] if stills else animated)))
        subprocess.run(['node','-e',CAPTURE,str((out/html).resolve()),folder],check=True)
        for *_,name in shots:
            (out/(name+'.png')).write_bytes((staging/(name+'.png')).read_bytes())
        if stills:
            return

        def picture(name):
            with Image.open(staging/(name+'.png')) as image:
                return image.convert('RGB').resize((930,609),Image.Resampling.LANCZOS)
        sample = Image.new('RGB',(930,609*len(shots)))
        for i,(*_,name) in enumerate(shots):
            sample.paste(picture(name),(0,i*609))
        palette = sample.quantize(192,dither=Image.Dither.NONE)
        frames = [picture(name).quantize(palette=palette,dither=Image.Dither.NONE) for *_,name in animated]
        frames[0].save(out/gif,save_all=True,append_images=frames[1:],loop=0,disposal=1,
                       duration=delays,optimize=True)
    with Image.open(out/gif) as g:
        if g.n_frames!=len(delays):
            raise ValueError('Missing frames')
        for i,d in enumerate(delays):
            g.seek(i)
            if g.info['duration']!=d:
                raise ValueError('Frame timing mismatch')
    print(f'{len(delays)} frames, {(out/gif).stat().st_size/1e6:.2f} MB')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--rise-mm',type=int,choices=(50,60,70,80),default=50)
    p.add_argument('--html-only',action='store_true')
    args=p.parse_args()
    scene=demo(args.out,args.seed,args.rise_mm)
    if not args.html_only:
        capture(args.out,scene)
