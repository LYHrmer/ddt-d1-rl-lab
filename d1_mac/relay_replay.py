"""Three fixed-speed #43202 failures plus a switching-speed trial, paired with Relay in one offline player.

python -m d1_mac.relay_replay OUT [--html-only]
"""
import argparse
import base64
import gzip
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from d1_gpu_lab import assets
from . import quad_replay as quad, traction_replay as traction
from .d435_run import digest
from .relay_audit import speed_changes
from .robust_replay import Encoder, HERE, STEP_MS
from .view3d import renderer_files

SEED = 43202
CASES = (('quad_cross',.68),('quad_cross',.52),('quad_split',.52),
         ('quad_cross',.68,speed_changes(.68)))
HTML, GIF = 'D1-Relay.html','D1-Relay.gif'


def interference(p):
    """Find the active non-wheel constraint used by the simulator's fall guard."""
    terrain = assets.model_ids(p.m).terrain_geoms
    for c in p.d.contact:
        a,b = c.geom
        if c.efc_address<0 or (a in terrain)==(b in terrain):
            continue
        if b in terrain:
            a,b = b,a
        if b not in p.w:
            return dict(body=p.m.body(int(p.m.geom_bodyid[b])).name,
                        piece=p.m.geom(a).name,distance_mm=1000.*c.dist,position=c.pos.tolist())


class Observer(quad.Observer):
    def __call__(self,s):
        p = s.p
        if not self.rows:
            self.relay = bool(s.relay)
        super().__call__(s)
        wheel = np.asarray(p.last[2::3],float)
        assist = np.asarray(s.quad.assist if self.relay else [0.,0.],float)
        if any(a.shape!=(2,) or not np.isfinite(a).all() for a in (wheel,assist)):
            raise ValueError('Expected two wheel-speed offsets for each channel')
        # World heights relative to the level floor. Not local edge clearance.
        hub = 1000.*(p.d.geom_xpos[p.w,2]-assets.WHEEL_RADIUS)
        self.rows[-1].update(wheel=wheel.tolist(),assist=assist.tolist(),hub=hub.tolist())
        self.hit = interference(p) if s.terminal=='fallen' else None

    def finalize(self,report):
        clip = super().finalize(report)
        if not math.isclose(self.rows[-1]['x'],report['x']):
            raise ValueError('Different last physics states')
        advance = self.rows[-1]['x']-self.rows[-126]['x'] if len(self.rows)>125 else None
        clip['report'].update(relay=self.relay,interference=self.hit,advance_2_5_m=advance,
                              peak_assist=np.abs([r['assist'] for r in self.rows]).max(0).tolist())
        return clip


def markers(clips,segments):
    """Use the failed run's final position as a common spatial reference."""
    current,old = (c['rows'] for c in clips)
    stop = len(old)-1
    x = old[-1]['x']
    near = [i for i,r in enumerate(current) if x-.45<=r['x']<=x+.65]
    events = {0:'起点'}
    for s in segments:
        i = next((k for k,r in enumerate(current) if r['x']>=s['x']),None)
        if i and abs(i-stop)>20:
            events[i] = s['name']
    shots = {}
    def mark(name,tick,label):
        shots[name] = tick
        events[tick] = ' · '.join(filter(None,(events.get(tick),label)))
    if near:
        def raised(i,j):
            row = current[i]
            return row['lift'][j]>.05 and row['hub'][j]>10. and row['load'][j]<=20.
        front = [i for i in near if raised(i,0)]
        if front:
            mark('lift',max(front,key=lambda i:current[i]['hub'][0]),'左前抬轮')
        focus = max(near,key=lambda i:max(map(abs,current[i]['assist'])))
        if max(map(abs,current[focus]['assist']))>.005:
            mark('assist',focus,'附加补偿')
        rear = [i for i in near if i>shots.get('lift',0) and current[i]['load'][0]>20. and raised(i,2)]
        if rear:
            mark('rear',max(rear,key=lambda i:current[i]['hub'][2]),'前承重 · 后抬轮')
    mark('failure',stop,'上轮终止')
    after = next((i for i,r in enumerate(current) if r['x']>=x+.5),None)
    if after is not None:
        mark('progress',after,'越过卡点 0.5 m')
    evidence = {}
    for name,t in shots.items():
        evidence[name] = dict(time_s=t*STEP_MS/1000,
                              new=current[t] if t<len(current) else None,
                              old=old[t] if t<len(old) else None)
    return dict(events=[dict(tick=t,name=v) for t,v in sorted(events.items())],
                shots=shots,evidence=evidence)


def paired(enc,name,speed,switches=()):
    from .relay_audit import run
    geometry,clips = None,[]
    for mode in ('new','old'):
        obs = Observer(enc)
        result = run(name,SEED,speed,mode=mode,callback=obs,switches=switches)
        if obs.relay!=(mode=='new') or (geometry is not None and obs.geometry!=geometry):
            raise ValueError('Controller or layout mismatch')
        geometry = obs.geometry
        clips.append(obs.finalize(result))
    a,b = (c['offset'] for c in clips)
    stride = obs.nobjects*28
    if enc.binary[a:a+stride]!=enc.binary[b:b+stride]:
        raise ValueError('Different starting poses')
    return dict(**geometry,dt=STEP_MS,seed=SEED,clips=clips,objects=obs.nobjects,request=speed,
                title='复合越野道' if name=='quad_cross' else '左右错台',
                switches=switches,key=f'{name}_{speed:.2f}'+('_switch' if switches else ''),
                ticks=max(c['report']['ticks'] for c in clips),
                **markers(clips,geometry['segments']))


def hashes():
    from .relay_policy import FILE
    return dict(**traction.hashes(),relay_sha256=digest(FILE))


def player(enc,scenes):
    # Share the calibrated model, collision meshes, camera controls, playback
    # clock and WebGL setup with the original Quad and Traction players.
    base = (HERE/'robust_replay.html').read_text()
    engine = base[base.index('async function main()'):base.index(' const tile=')]
    engine += base[base.index(' const blur='):base.index(' for(const name of courses)for(const c of')]
    old = (HERE/'quad_player.html').read_text()
    shell = old[:old.index('<p>两车')]
    shell = shell.replace('越野场地','同场对比').replace('四腿独立控制','Relay 与 Traction')
    shell = shell.replace('<option value="side">侧视','<option value="left">左侧特写</option><option value="side">右侧')
    shared = old[old.index('function text('):old.index('__ENGINE__')]
    render = old[old.index(' const {clips,ticks'):old.index(' const forceMax=')]
    render = render.replace("if(mode==='top')","if(mode==='left'||mode==='auto'){const z=mode==='left'?1:zoom(i);span=2.05-.54*z;dir=V(-.7+.5*z,3.8,2.5-1.24*z)} if(mode==='top')")
    playback = old[old.index(' function pause('):old.index(' document.title=')]
    playback += old[old.index(' for(const event of meta.events)'):old.index(" $('detail').textContent")]
    js,license_text = renderer_files()
    meta = dict(dt=STEP_MS,seed=SEED,meshes=enc.meshes,parts=enc.parts,scenes=scenes)
    return ((HERE/'relay_player.html').read_text().replace('__SHELL__',shell)
            .replace('__COMMON__',shared).replace('__RENDER__',render)
            .replace('__ENGINE__',engine).replace('__PLAYBACK__',playback)
            .replace('__THREE_LICENSE__',license_text.decode())
            .replace('__THREE_MODULE__',base64.b64encode(js).decode())
            .replace('__META__',json.dumps(meta,ensure_ascii=False,allow_nan=False,separators=(',',':')))
            .replace('__DATA__',base64.b64encode(gzip.compress(enc.binary,5,mtime=0)).decode()))


def demo(out):
    frozen = hashes()
    enc = Encoder()
    scenes = [paired(enc,*case) for case in CASES]
    if hashes()!=frozen:
        raise ValueError('Weights changed while recording the comparison')
    cases = {}
    for scene in scenes:
        a,b = (c['report'] for c in scene['clips'])
        cases[scene['key']] = dict(current=a,previous=b,events=scene['events'],evidence=scene['evidence'])
        print(scene['key'],a['audit']['terminal'],a['duration_s'],b['audit']['terminal'],b['duration_s'],flush=True)
    result = dict(**frozen,seed=SEED,sample_ms=STEP_MS,leg_order=['FL','FR','RL','RR'],cases=cases)
    out.mkdir(exist_ok=True,parents=True)
    (out/HTML).write_text(player(enc,scenes))
    (out/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    return scenes


def schedule(scene):
    """Full 0.68 m/s run with synchronous slow motion around contact."""
    end = scene['ticks']
    stamps = set(range(0,end,20)) | {e['tick'] for e in scene['events']}
    stamps.update(c['report']['ticks'] for c in scene['clips'])
    stop = scene['shots']['failure']
    lo,hi = max(0,stop-31),min(stop+43,end)
    stamps.update(range(lo,hi+1,2))
    stamps.update(t+1 for t in scene['shots'].values() if t<end)
    frames,delays = [],[]
    stamps = sorted(stamps)
    for i,t in enumerate(stamps):
        rate = STEP_MS/1000 if t in scene['shots'].values() else .5 if lo<=t<hi else 4
        frames.append([t,rate,f'f{t}'])
        delays.append(1000 if t==end else max(10,round((stamps[i+1]-t)*STEP_MS/rate,-1)))
    return frames,delays


def capture(out,scenes,stills=False):
    primary = scenes[0]
    frames,delays = schedule(primary)
    shots = [[t,0,label] for label,t in primary['shots'].items()]
    shots.extend([[primary['ticks'],0,'result'],[primary['shots']['failure'],0,'preview']])
    # The existing capture script passes its first field directly to seek.
    others = [[dict(index=i,tick=scenes[i]['shots']['failure']),0,name]
              for i,name in ((1,'cross52'),(2,'split52'),(3,'switch'))]
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp/'index.json').write_text(json.dumps(shots+([] if stills else frames)+others))
        subprocess.run(['node','-e',quad.CAPTURE,str((out/HTML).resolve()),folder],check=True)
        for *_,name in shots+others:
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
    p.add_argument('--html-only',action='store_true')
    args = p.parse_args()
    scenes = demo(args.out)
    if not args.html_only:
        capture(args.out,scenes)
