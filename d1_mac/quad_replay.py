"""Offline D1 comparison on the four asymmetric MuJoCo tracks.

python -m d1_mac.quad_replay OUT [--seed 0] [--html-only]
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

from .d435_run import digest
from .quad_world import COURSES
from .robust_replay import Encoder, HERE, STEP_MS
from .split_audit import vertical_force
from .summit_audit import policy
from .vector_replay import velocity
from .view3d import renderer_files


MAIN = 'quad_cross'
HTML = {n:'D1-Quad'+('' if n==MAIN else '-'+n.split('_')[1])+'.html' for n in COURSES}
GIF = 'D1-Quad.gif'
SPEED = .60


def transforms(data,ids):
    """World xyz + xyzw, for Three.js, in precisely the given geometry order."""
    out = np.empty((len(ids),7),dtype='<f4')
    quat = np.empty(4)
    for i,g in enumerate(ids):
        mj.mju_mat2Quat(quat,data.geom_xmat[g])
        out[i,:3] = data.geom_xpos[g]
        out[i,3:6] = quat[1:]
        out[i,6] = quat[0]
    return out


def loads(p):
    """Instantaneous upward wheel force at the recorded physics state."""
    total = np.zeros(4)
    f = np.empty(6)
    wheels = {g:j for j,g in enumerate(p.w)}
    for i,c in enumerate(p.d.contact):
        if c.efc_address<0:
            continue
        wheel = c.geom1 if c.geom1 in wheels else c.geom2
        if wheel in wheels:
            mj.mj_contactForce(p.m,p.d,i,f)
            total[wheels[wheel]] += max(0.,vertical_force(c,f,wheel))
    return total.tolist()


class Observer:
    """Observe only. The visual model has no free stone bodies."""
    def __init__(self,enc):
        self.enc = enc
        self.offset = len(enc.binary)
        self.rows = []
        self.geometry = None

    def __call__(self,s):
        enc,p = self.enc,s.p
        if not self.rows:
            w = s.world
            self.geometry = dict(goal=s.goal,width=s.width,pieces=w.pieces,segments=w.segments)
            self.new = s.quad is not None
            self.summit = bool(s.fused and s.balance)
            self.start = p.tick
            self.stones = [p.m.geom(g['name']).id for g in w.pieces if g['dynamic']]
            self.origin = p.d.geom_xpos[self.stones,:2].copy()
            self.nobjects = len(enc.ids)+len(self.stones)
        if p.tick!=self.start+len(self.rows):
            raise ValueError('Non-contiguous control timestamps')
        # The calibrated factory camera, legs and wheels must use the same
        # integrated joint state as the moving stones. Never reset either.
        enc.data.qpos[:] = p.d.qpos[:enc.model.nq]
        mj.mj_fwdPosition(enc.model,enc.data)
        poses = transforms(enc.data,enc.ids)
        rocks = transforms(p.d,self.stones)
        lift = -np.asarray(p.last_legs)[:,2]
        if not (np.isfinite(poses).all() and np.isfinite(rocks).all()
                and lift.shape==(4,) and np.isfinite(lift).all()):
            raise ValueError('Invalid poses or applied leg targets')
        enc.binary.extend(poses.tobytes())
        enc.binary.extend(rocks.tobytes())
        shift = p.d.geom_xpos[self.stones,:2]-self.origin
        slide = float(np.linalg.norm(shift,axis=1).max(initial=0.))*1000.
        rot = p.d.xmat[p.b]
        yaw = math.degrees(math.atan2(rot[3],rot[0]))
        if self.rows:
            prev = self.rows[-1]['yaw']
            yaw = prev+math.remainder(yaw-prev,360.)
        x,y,z = map(float,p.d.qpos[:3])
        row = dict(x=x,y=y,z=z,yaw=yaw,pitch=math.degrees(math.atan2(rot[6],math.hypot(rot[0],rot[3]))),
                   roll=math.degrees(math.atan2(rot[7],rot[8])),lift=lift.tolist(),load=loads(p),slide=slide)
        self.rows.append(row)
        row['speed'] = velocity(self.rows,len(self.rows)-1)[0]

    def finalize(self,report):
        count = len(self.rows)
        if count<2 or len(self.enc.binary)-self.offset!=count*self.nobjects*28:
            raise ValueError('Incomplete pose stream')
        stats = dict(quad=self.new,summit=self.summit,ticks=count-1,duration_s=(count-1)*STEP_MS/1000,
                     max_stone_slide_mm=max(r['slide'] for r in self.rows),
                     max_applied_lift_rad=np.max([r['lift'] for r in self.rows],axis=0).tolist(),
                     audit=report)
        if (not math.isclose(stats['duration_s'],report['time_s'])
                or not math.isclose(stats['max_stone_slide_mm'],max(report['slide_mm'],default=0.),abs_tol=1e-6)
                or not np.allclose(stats['max_applied_lift_rad'],report['peak_flex'])):
            raise ValueError('Mismatch between replay and audit')
        return dict(offset=self.offset,rows=self.rows,report=stats)


def markers(rows,segments):
    events = {0:'起点'}
    for seg in segments:
        if seg['x']<=0:
            continue
        tick = next((i for i,r in enumerate(rows) if r['x']>=seg['x']),None)
        if tick is not None:
            events[tick] = seg['name']
    moved = next((i for i,r in enumerate(rows) if r['slide']>1.),None)
    if moved is not None:
        events.setdefault(moved,'石块移动')
    diff = [max(abs(a-b) for a,b in zip(r['lift'][::2],r['lift'][1::2])) for r in rows]
    if max(diff)>.001:
        events[int(np.argmax(diff))] = '左右差最大'
    return [dict(tick=i,name=events[i]) for i in sorted(events)]


def paired(enc,name,seed=0):
    from .quad_audit import run
    geometry = None
    clips = []
    for new in (True,False):
        trace = Observer(enc)
        report = run(name,seed=seed,speed=SPEED,quad=new,callback=trace)
        if trace.new!=new or (not new and not trace.summit):
            raise ValueError('Controller order changed')
        if geometry is not None and trace.geometry!=geometry:
            raise ValueError('Course layouts differ')
        geometry = trace.geometry
        clips.append(trace.finalize(report))
    stride = trace.nobjects*28
    a,b = [c['offset'] for c in clips]
    if enc.binary[a:a+stride]!=enc.binary[b:b+stride]:
        raise ValueError('Initial vehicle or stone poses differ')
    events = markers(clips[0]['rows'],geometry['segments'])
    prior = clips[1]['report']
    if prior['audit']['terminal']=='stall' and all(e['tick']!=prior['ticks'] for e in events):
        events.append(dict(tick=prior['ticks'],name='上轮卡住'))
        events.sort(key=lambda e:e['tick'])
    return dict(**geometry,name=name,seed=seed,title=COURSES[name],request=SPEED,
                clips=clips,objects=trace.nobjects,ticks=max(c['report']['ticks'] for c in clips),
                events=events)


def hashes():
    from .quad_policy import FILE
    return dict(quad_sha256=digest(FILE),**policy(new=True))


def page(out,enc,scene):
    meta = dict(**scene,dt=STEP_MS,meshes=enc.meshes,parts=enc.parts,
                links=[dict(name=n,title=COURSES[n],href=HTML[n]) for n in (MAIN,*[n for n in COURSES if n!=MAIN])])
    shared = (HERE/'robust_replay.html').read_text()
    engine = shared[shared.index('async function main()'):shared.index(' const tile=')]
    engine += shared[shared.index(' const blur='):shared.index(' for(const name of courses)for(const c of')]
    js,license_text = renderer_files()
    document = ((HERE/'quad_player.html').read_text().replace('__ENGINE__',engine)
                .replace('__THREE_LICENSE__',license_text.decode())
                .replace('__THREE_MODULE__',base64.b64encode(js).decode())
                .replace('__META__',json.dumps(meta,allow_nan=False,ensure_ascii=False,separators=(',',':')))
                .replace('__DATA__',base64.b64encode(gzip.compress(enc.binary,5,mtime=0)).decode()))
    out.mkdir(exist_ok=True,parents=True)
    (out/HTML[scene['name']]).write_text(document)


def demo(out,seed=0):
    frozen = hashes()
    summary = dict(**frozen,seed=seed,sample_ms=STEP_MS,request_mps=SPEED,leg_order=['FL','FR','RL','RR'],
                   lift='Negative applied calf offset in rad, after clipping and delay.',
                   slide='Maximum horizontal distance of a stone centre from its initial recorded position in mm.',
                   courses={})
    for name in (MAIN,*[n for n in COURSES if n!=MAIN]):
        enc = Encoder()
        scene = paired(enc,name,seed)
        if hashes()!=frozen:
            raise ValueError('Weights changed during replay')
        page(out,enc,scene)
        if name==MAIN:
            main = scene
        a,b = [c['report'] for c in scene['clips']]
        summary['courses'][name] = dict(goal_m=scene['goal'],width_m=scene['width'],events=scene['events'],
                                       current=a,previous=b)
        print(name,[(c['report']['duration_s'],round(c['rows'][-1]['x'],3)) for c in scene['clips']],flush=True)
    (out/'metrics.json').write_text(json.dumps(summary,allow_nan=False,ensure_ascii=False,indent=2)+'\n')
    return main


CAPTURE = r"""
const {chromium}=require('playwright'),{pathToFileURL}=require('node:url');
const {readFileSync,writeFileSync}=require('node:fs'),{join}=require('node:path');
const [filename,dir]=process.argv.slice(1);
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.D1_CHROME||
   '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
   args:['--enable-unsafe-swiftshader','--disable-background-networking','--disable-extensions']});
 try{
   const p=await browser.newPage({offline:true,reducedMotion:'reduce',viewport:{width:1320,height:960}});
   p.on('pageerror',e=>console.error(e.message.slice(0,240)));
   await p.goto(pathToFileURL(filename).href);
   await p.waitForFunction(()=>!!window.quad,null,{timeout:30000});
   for(const [tick,rate,name] of JSON.parse(readFileSync(join(dir,'index.json')))){
     const png=await p.evaluate(([tick,rate])=>{
       quad.seek(tick);
       if(rate){
         rect(518,13,74,34,'#2d5163',6);text(rate+'×',555,30,19,'white','center');
       }
       return document.getElementById('board').toDataURL().split(',')[1]
     },[tick,rate]);
     writeFileSync(join(dir,name+'.png'),Buffer.from(png,'base64'));
   }
 }finally{await browser.close()}
})().catch(e=>{console.error(String(e.stack).slice(0,500));process.exitCode=1});
"""


def schedule(scene):
    ticks = scene['ticks']
    events = {e['name']:e['tick'] for e in scene['events']}
    times = set(range(0,ticks,12)) | set(events.values()) | {c['report']['ticks'] for c in scene['clips']}
    slow = set()
    for label in ('石块移动','左右差最大'):
        if label in events:
            a,b = max(0,events[label]-15),min(ticks,events[label]+15)
            times.update(range(a,b+1,4))
            slow.update(range(a,b+1))
    ordered = sorted(times)
    frames,delays = [],[]
    for i,t in enumerate(ordered):
        rate = 1 if t in slow else 3
        frames.append([t,rate,f'f{t}'])
        delays.append(max(10,round((ordered[i+1]-t)*STEP_MS/rate,-1)) if t<ticks else 1000)
    return frames,delays


def capture(out,scene,stills=False):
    rows = scene['clips'][0]['rows']
    shots = []
    for name,stage in (('preview','松散石阵'),('split','左右错台'),('bank','交替横坡')):
        points = [s['x'] for s in scene['segments']]
        i = next(j for j,v in enumerate(scene['segments']) if v['name']==stage)
        ids = [j for j,r in enumerate(rows) if points[i]<=r['x']<points[i+1]]
        if not ids:
            continue
        def score(j):
            lift = rows[j]['lift']
            return abs(rows[j]['roll']) if name=='bank' else max(abs(a-b) for a,b in zip(lift[::2],lift[1::2]))
        shots.append([max(ids,key=score),0,name])
    shots.append([scene['ticks'],0,'result'])
    frames,delays = schedule(scene)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp/'index.json').write_text(json.dumps(shots+([] if stills else frames)))
        subprocess.run(['node','-e',CAPTURE,str((out/HTML[MAIN]).resolve()),folder],check=True)
        for *_,name in shots:
            (out/(name+'.png')).write_bytes((tmp/(name+'.png')).read_bytes())
        if stills:
            return

        def picture(name):
            with Image.open(tmp/(name+'.png')) as image:
                return image.convert('RGB').resize((930,609),Image.Resampling.LANCZOS)
        sample = Image.new('RGB',(930,609*len(shots)))
        for i,(*_,name) in enumerate(shots):
            sample.paste(picture(name),(0,i*609))
        palette = sample.quantize(192,dither=Image.Dither.NONE)
        images = [picture(name).quantize(palette=palette,dither=Image.Dither.NONE) for *_,name in frames]
        images[0].save(out/GIF,save_all=True,append_images=images[1:],loop=0,disposal=1,
                       duration=delays,optimize=True)
    with Image.open(out/GIF) as g:
        if g.n_frames!=len(delays):
            raise ValueError('Missing GIF frames')
        for i,d in enumerate(delays):
            g.seek(i)
            if g.info['duration']!=d:
                raise ValueError('Frame timing mismatch')
    print(f'{len(delays)} frames, {(out/GIF).stat().st_size/1e6:.2f} MB')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--html-only',action='store_true')
    args = p.parse_args()
    scene = demo(args.out,args.seed)
    if not args.html_only:
        capture(args.out,scene)
