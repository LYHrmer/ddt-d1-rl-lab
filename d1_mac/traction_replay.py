"""D1 Traction versus Quad, the same #44112 cross-country failure.

python -m d1_mac.traction_replay OUT [--seed 44112] [--html-only]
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

from . import quad_replay as quad
from .d435_run import digest
from .quad_policy import DX,WHEEL
from .robust_replay import Encoder, HERE, STEP_MS
from .view3d import renderer_files


SEED, SPEED = 44112,.60
HTML, GIF = 'D1-Traction.html','D1-Traction.gif'
CONTACT_N = 20.


def telemetry(actor):
    """The policy samples contact before the action goes into the motor FIFO."""
    front = np.asarray(actor.force[:2],dtype=float)
    z = np.asarray(actor.height[2:4],dtype=float)
    delta = np.asarray(actor.correction,dtype=float)
    if any(a.shape!=(2,) or not np.isfinite(a).all() for a in (front,z,delta)):
        raise ValueError('Expected two finite front loads, rear heights and corrections')
    return dict(front=front.tolist(),contact=(front>CONTACT_N).tolist(),
                valid=[bool(v) for v in actor.valid[2:4]],raw=((z-delta)*1000.).tolist(),
                delta=(delta*1000.).tolist(),corrected=(z*1000.).tolist())


class Observer(quad.Observer):
    def fourth_load(self,p):
        """Resolve just the fourth loose stone's contribution to front loads."""
        load = [0.,0.]
        if len(self.stones)<4:
            return load
        rock = self.stones[3]
        for i,c in enumerate(p.d.contact):
            if c.efc_address<0 or rock not in c.geom:
                continue
            wheel = c.geom1 if c.geom2==rock else c.geom2
            if wheel in p.w[:2]:
                f = np.empty(6)
                mj.mj_contactForce(p.m,p.d,i,f)
                load[p.w.index(wheel)] += max(0.,quad.vertical_force(c,f,wheel))
        return load

    def source(self,actor,j):
        """Find a prior measured load in the corrected rear preview's winning bin.

        Mirror only the spatial lookup for attribution. Commands and corrections
        displayed in the player always come from the policy, never this lookup.
        """
        history = self.history[j]
        memory = actor.memory[j]
        tick = len(self.rows)-1
        for k,value in memory.items():
            if k not in history or value!=history[k][0]:
                history[k] = value,tick
        self.history[j] = {k:history[k] for k in memory}
        if not actor.correction[j]:
            return None
        ax = WHEEL[j+2]
        lead = actor.w[1]+.085*(actor.map.v-.6)
        scores = []
        for x in (ax,ax+.5*lead,ax+lead,ax-.045):
            k = math.floor((actor.map.travel+x)/DX+.5)
            terms = [(memory.get(key,0.)*weight,key) for key,weight in ((k,.6),(k-1,.2),(k+1,.2))]
            scores.append((actor.map.sample(j,x)+sum(v for v,_ in terms),terms))
        height,terms = max(scores,key=lambda a:a[0])
        if not math.isclose(height,actor.height[j+2],abs_tol=1e-8):
            return None
        value,key = max(terms,key=lambda p:abs(p[0]))
        if not value:
            return None
        t = history[key][1]
        return t if t<tick and self.rows[t]['contact'][j] else None

    def __call__(self,s):
        if s.quad is None:
            raise ValueError('Both policies require four-leg control')
        if not self.rows:
            self.traction = bool(s.traction)
            self.history = [{},{}]
            self.last_fourth = [0.,0.]
        super().__call__(s)
        self.rows[-1].update(telemetry(s.quad))
        # Match the same pre-decision sample as s.quad.force.
        self.rows[-1]['fourth'] = self.last_fourth
        self.last_fourth = self.fourth_load(s.p)
        self.rows[-1]['source'] = [self.source(s.quad,j) for j in range(2)] if self.traction else [None,None]

    def finalize(self,report):
        clip = super().finalize(report)
        rows = self.rows
        if not math.isclose(rows[-1]['x'],report['x']):
            raise ValueError('Replay and evaluation do not end at the same state')
        if not np.allclose([r['front'] for r in rows[1:]],[r['load'][:2] for r in rows[:-1]]):
            raise ValueError('Front contact data are not aligned with the preceding physics states')
        clip['report'].update(traction=self.traction,
                              peak_lateral_m=max(abs(r['y']) for r in rows),
                              peak_yaw_deg=max(abs(r['yaw']) for r in rows),
                              peak_correction_mm=np.abs([r['delta'] for r in rows]).max(axis=0).tolist())
        return clip


def cue_points(rows):
    """Select observed changes on one side. Do not invent an absent response."""
    candidates = []
    for j in (0,1):
        for i,r in enumerate(rows[:-1]):
            source = r['source'][j]
            if source is not None and abs(r['delta'][j])>.1:
                before,after = r['lift'][j+2],rows[i+1]['lift'][j+2]
                in_rocks = 1.55<=rows[source]['x']<=r['x']<=6.95
                fourth = rows[source]['fourth'][j]>CONTACT_N
                candidates.append((after>.05,in_rocks,fourth,after>before,
                                   abs(r['delta'][j]),after-before,i,j,source))
    if not candidates:
        return {}
    lifting,*_,i,j,last = max(candidates)
    result = dict(side=j,contact=last,correction=i,front_n=rows[last]['front'][j],
                  fourth_n=rows[last]['fourth'][j],before_rad=rows[i]['lift'][j+2],
                  raw_mm=rows[i]['raw'][j],delta_mm=rows[i]['delta'][j],
                  corrected_mm=rows[i]['corrected'][j])
    if lifting:
        result.update(lift=i+1,lift_rad=rows[i+1]['lift'][j+2])
    return result


def markers(clips,segments):
    lead,old = (c['rows'] for c in clips)
    events = {0:'起点'}
    for s in segments:
        if s['x']>0:
            i = next((i for i,r in enumerate(lead) if r['x']>=s['x']),None)
            if i is not None:
                events[i] = s['name']
    shots = {}
    first = [next((i for i,r in enumerate(rows) if max(r['fourth'])>CONTACT_N),None)
             for rows in (lead,old)]
    if first[1] is not None:
        shots['rock4'] = first[1]
        events[first[1]] = '第四块松石'
    yaw = max(range(len(old)),key=lambda i:abs(old[i]['yaw']))
    shots['yaw'] = yaw
    events[yaw] = '上轮最大偏航'
    focus = dict(rock4_new=first[0],rock4_old=first[1],yaw_tick=yaw,
                 old_deg=old[yaw]['yaw'],new_deg=lead[min(yaw,len(lead)-1)]['yaw'])
    cue = cue_points(lead)
    if cue:
        side = '左右'[cue['side']]
        for key,label in [('contact','前轮接触'),('correction','后轮修正'),('lift','后轮收腿')]:
            if key in cue:
                shots[key] = cue[key]
                events[cue[key]] = side+label
    drift = next((i for i,r in enumerate(old) if abs(r['y'])>=.25),None)
    if drift is not None:
        shots['drift'] = drift
        events[drift] = '上轮偏移 25 cm'
    if clips[1]['report']['audit']['terminal']=='outside':
        shots['outside'] = len(old)-1
        events[len(old)-1] = '上轮越界'
    return dict(events=[dict(tick=i,name=events[i]) for i in sorted(events)],cue=cue,shots=shots,focus=focus)


def paired(enc,seed=SEED):
    from .traction_audit import run
    geometry = None
    clips = []
    for mode in ('new','old'):
        observer = Observer(enc)
        result = run(quad.MAIN,seed=seed,speed=SPEED,mode=mode,callback=observer)
        if observer.traction!=(mode=='new'):
            raise ValueError('Unexpected controller')
        if geometry is not None and geometry!=observer.geometry:
            raise ValueError('Different physical layouts')
        geometry = observer.geometry
        clips.append(observer.finalize(result))
    stride = observer.nobjects*28
    a,b = (c['offset'] for c in clips)
    if enc.binary[a:a+stride]!=enc.binary[b:b+stride]:
        raise ValueError('Different initial robot or stone poses')
    return dict(**geometry,clips=clips,objects=observer.nobjects,request=SPEED,seed=seed,
                ticks=max(c['report']['ticks'] for c in clips),contact_n=CONTACT_N,
                **markers(clips,geometry['segments']))


def hashes():
    from .traction_policy import FILE
    return dict(**quad.hashes(),traction_sha256=digest(FILE))


def export(out,enc,scene,checks):
    meta = dict(**scene,dt=STEP_MS,meshes=enc.meshes,parts=enc.parts)
    # Use the original renderer and Quad scene, including its stone ordering.
    base = (HERE/'robust_replay.html').read_text()
    engine = base[base.index('async function main()'):base.index(' const tile=')]
    engine += base[base.index(' const blur='):base.index(' for(const name of courses)for(const c of')]
    old = (HERE/'quad_player.html').read_text()
    shell = old[:old.index('<nav id="routes"')]+old[old.index('<article>'):old.index('<p>两车')]
    render = old[old.index('function text('):old.index(' const forceMax=')]
    render = render.replace("if(mode==='top')","if(mode==='auto')span*=closeUp(i); if(mode==='top')")
    playback = old[old.index(' function pause('):old.index(' document.title=')]
    playback += old[old.index(' for(const event of meta.events)'):old.index(" $('detail').textContent")]
    js,license_text = renderer_files()
    html = ((HERE/'traction_player.html').read_text().replace('__SHELL__',shell)
            .replace('__RENDER__',render).replace('__ENGINE__',engine).replace('__PLAYBACK__',playback)
            .replace('__THREE_LICENSE__',license_text.decode())
            .replace('__THREE_MODULE__',base64.b64encode(js).decode())
            .replace('__META__',json.dumps(meta,allow_nan=False,ensure_ascii=False,separators=(',',':')))
            .replace('__DATA__',base64.b64encode(gzip.compress(enc.binary,5,mtime=0)).decode()))
    a,b = [c['report'] for c in scene['clips']]
    summary = dict(**checks,seed=scene['seed'],request_mps=SPEED,sample_ms=STEP_MS,
                   goal_m=scene['goal'],contact_n=CONTACT_N,events=scene['events'],cue=scene['cue'],
                   focus=scene['focus'],current=a,previous=b)
    out.mkdir(exist_ok=True,parents=True)
    (out/HTML).write_text(html)
    (out/'metrics.json').write_text(json.dumps(summary,allow_nan=False,indent=2,ensure_ascii=False)+'\n')


def demo(out,seed=SEED):
    frozen = hashes()
    enc = Encoder()
    scene = paired(enc,seed)
    if hashes()!=frozen:
        raise ValueError('Policy changed during comparison')
    export(out,enc,scene,frozen)
    for c in scene['clips']:
        r = c['report']
        print(r['audit']['terminal'],r['duration_s'],r['peak_lateral_m'],r['peak_yaw_deg'],flush=True)
    return scene


def schedule(scene):
    """Advance both sides together, in slow motion around the one-tick FIFO."""
    end = scene['ticks']
    times = set(range(0,end,16)) | {e['tick'] for e in scene['events']}
    times.update(c['report']['ticks'] for c in scene['clips'])
    rates = {}
    for label,span,stride,rate in [('drift',25,4,1),('outside',22,4,1),
                                   ('contact',12,4,1),('correction',7,1,.25),
                                   ('rock4',12,1,.25),('yaw',16,1,.25)]:
        t = scene['shots'].get(label)
        if t is not None:
            lo,hi = max(0,t-span),min(end,t+span)
            times.update(range(lo,hi+1,stride))
            times.add(hi)
            rates.update(dict.fromkeys(range(lo,hi),rate))
    # Keep each highlighted 20 ms sample legible in the GIF. Its speed
    # badge applies to both vehicles and the source timestamps stay intact.
    for key in ('rock4','yaw','contact','correction','lift'):
        t = scene['shots'].get(key)
        if t is not None and t<end:
            times.update((t,t+1))
            rates[t] = STEP_MS/1000
    frames,delays = [],[]
    points = sorted(times)
    for i,t in enumerate(points):
        rate = rates.get(t,4)
        frames.append([t,rate,f'f{t}'])
        delays.append(1000 if t==end else max(10,round((points[i+1]-t)*STEP_MS/rate,-1)))
    return frames,delays


def capture(out,scene,stills=False):
    shots = dict(scene['shots'],result=scene['ticks'])
    shots['preview'] = (shots['rock4']+shots['yaw'])//2 if 'rock4' in shots else scene['ticks']//3
    frames,delays = schedule(scene)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        index = [[t,0,name] for name,t in shots.items()]
        (tmp/'index.json').write_text(json.dumps(index+([] if stills else frames)))
        subprocess.run(['node','-e',quad.CAPTURE,str((out/HTML).resolve()),folder],check=True)
        for name in shots:
            (out/(name+'.png')).write_bytes((tmp/(name+'.png')).read_bytes())
        if stills:
            return

        def picture(name):
            with Image.open(tmp/(name+'.png')) as im:
                return im.convert('RGB').resize((930,609),Image.Resampling.LANCZOS)
        palette = Image.new('RGB',(930,609*len(shots)))
        for i,name in enumerate(shots):
            palette.paste(picture(name),(0,i*609))
        palette = palette.quantize(192,dither=Image.Dither.NONE)
        images = [picture(name).quantize(palette=palette,dither=Image.Dither.NONE) for _,_,name in frames]
        images[0].save(out/GIF,save_all=True,append_images=images[1:],loop=0,disposal=1,duration=delays,optimize=True)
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
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--html-only',action='store_true')
    args = p.parse_args()
    scene = demo(args.out,args.seed)
    if not args.html_only:
        capture(args.out,scene)
