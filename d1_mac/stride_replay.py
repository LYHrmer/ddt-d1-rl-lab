"""Replay #48131 from Mac MuJoCo and #48108 from the deployed MuJoCo WASM driver.

python -m d1_mac.stride_replay OUT --site .mac-cache/site [--html-only]
"""
import argparse
import base64
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from PIL import Image

from . import quad_replay as quad, relay_replay, web_stride
from .d435_run import digest
from .quad_audit import digest as layout_hash
from .quad_world import course
from .robust_replay import Encoder, HERE, STEP_MS
from .step_env import R
from .stride_audit import run, speed_changes
from .stride_policy import FILE
from .view3d import renderer_files

HTML, GIF = 'D1-Stride.html', 'D1-Stride.gif'
MAC = ('quad_split', 48131, .68)
WEB = ('quad_cross', 48108, .60)
ARMS = ('new','old')


def native(*, request=MAC, switches=None, runner=run, flag="stride"):
    if switches is None:
        switches = speed_changes(request[2])
    reports, traces = {}, {}
    for arm in ARMS:
        frames = traces[arm] = []

        def capture(s):
            p = s.p
            if getattr(s,flag) != (arm == 'new') or p.tick != 10 + len(frames):
                raise ValueError('Controller or clock mismatch')
            frames.append(dict(i=len(frames), q=p.d.qpos.tolist(), load=quad.loads(p),
                               lift=(-p.last_legs[:,2]).tolist(), wheel=p.d.qvel[9:22:4].tolist(),
                               hubs=p.d.geom_xpos[p.w].tolist(), assist=s.quad.assist.copy()))
            if s.terminal=='fallen':
                frames[-1]['interference'] = relay_replay.interference(p)

        reports[arm] = runner(*request, switches=switches, mode=arm, callback=capture)
    return reports, traces


def browser(site, *, driver=web_stride, request=WEB, switches=()):
    # The observer runs within the real Node audit. Only the recorded joint
    # positions cross back into native MuJoCo, for forward kinematics only.
    traces = {arm:[] for arm in ARMS}
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'frames.jsonl'
        observer = (HERE/'stride_record.mjs').resolve().as_uri()
        env = dict(os.environ, D1_STRIDE_RECORD=str(path),
                   NODE_OPTIONS=(os.getenv('NODE_OPTIONS','')+' --import '+observer).strip())
        route = driver.scene(*request[:2])
        reports, = driver.simulate(site, [route], request[2], ARMS, env=env, switches=switches)
        with path.open() as stream:
            for line in stream:
                frame = json.loads(line)
                traces[frame.pop('arm')].append(frame)
    return reports, traces


def clip(enc, frames, audit, focus, pieces, *, front=1):
    """Project the recorded robot and independent rock positions to STL poses."""
    data = enc.data
    offset = len(enc.binary)
    stones = [g['name'] for g in pieces if g['dynamic']]
    if stones != [f'rock_{i}' for i in range(len(stones))]:
        raise ValueError('Unexpected order of free joints')
    count = len(stones)
    rows = []
    w, _, _, z = focus['quat']
    a, b, _ = focus['size']
    edge = focus['pos'][0]-a*abs(1-2*z*z)-b*abs(2*w*z)
    wheels = list(enc.body.wheel_geoms)
    for i,f in enumerate(frames):
        q = np.asarray(f['q'])
        if f['i'] != i or q.shape != (23+7*count,) or not np.isfinite(q).all():
            raise ValueError('Invalid time or pose')
        data.qpos[:] = q[:23]
        mj.mj_fwdPosition(enc.model,data)
        hubs = np.asarray(f['hubs'])
        if not np.allclose(data.geom_xpos[wheels],hubs,atol=1.e-6,rtol=0):
            raise ValueError('Visual hub centres do not match physics')
        rocks = q[23:].reshape(count,7)
        if not i:
            origin = rocks[:,:2].copy()
        enc.binary.extend(quad.transforms(data,enc.ids).tobytes())
        enc.binary.extend(rocks[:,[0,1,2,4,5,6,3]].astype('<f4').tobytes())
        rot = data.xmat[enc.body.base_body]
        row = dict(x=q[0],y=q[1],z=q[2],yaw=math.degrees(math.atan2(rot[3],rot[0])),
                   pitch=math.degrees(math.atan2(rot[6],math.hypot(rot[0],rot[3]))),
                   roll=math.degrees(math.atan2(rot[7],rot[8])),
                   slide=float(np.linalg.norm(rocks[:,:2]-origin,axis=1).max(initial=0.))*1000.,
                   hub=((hubs[:,2]-R)*1000.).tolist(), ahead=((edge-hubs[:,0])*1000.).tolist(),
                   lift=f['lift'],load=f['load'],wheel=f['wheel'],assist=f['assist'])
        rows.append(row)
        row['speed'] = quad.velocity(rows,i)[0]

    n = len(rows)-1
    if n < 125 or len(enc.binary)-offset != (n+1)*(len(enc.ids)+count)*28:
        raise ValueError('Bad frame count')
    stats = dict(audit=audit, ticks=n, duration_s=n*STEP_MS/1000,
                 advance_2_5_m=rows[-1]['x']-rows[-126]['x'],
                 max_stone_slide_mm=max(r['slide'] for r in rows),
                 max_applied_lift_rad=np.max([r['lift'] for r in rows],axis=0).tolist())
    if (not math.isclose(stats['duration_s'],audit['time_s'])
            or abs(rows[-1]['x']-audit['x'])>1e-6
            or abs(stats['max_stone_slide_mm']-max(audit['slide_mm'],default=0.))>1e-6
            or not np.allclose(stats['max_applied_lift_rad'],audit['peak_flex'],atol=1e-6)):
        raise ValueError('Replay and audit diverged')
    # Study the affected wheel path at the previous stopping point. Distance is
    # to the initial footprint used by the scorer, not a local clearance.
    stats['approach'] = {}
    for j,name in ((front,'front'),(front+2,'rear')):
        target = next(t for t in audit['events'] if t['piece']==focus['name'] and t['leg']==j)
        first = next((i for i,r in enumerate(rows) if 0 < r['ahead'][j] < 240.
                      and r['hub'][j]>10. and r['lift'][j]>.05),None)
        distance = rows[first]['ahead'][j] if first is not None else None
        unloaded = next((i for i,r in enumerate(rows) if 0 < r['ahead'][j] < 240.
                         and r['hub'][j]>10. and r['lift'][j]>.05 and r['load'][j]<=20.),None)
        stats['approach'][name] = dict(first_tick=first, distance_mm=distance,
                                       first_load_n=rows[first]['load'][j] if first is not None else None,
                                       unloaded_tick=unloaded,early=target['early'],
                                       crossed=target['crossed'],aligned=target['aligned'])
    return dict(rows=rows,offset=offset,report=stats)


def markers(clips,segments,switches):
    rows, prior = (c['rows'] for c in clips)
    stop = len(prior)-1
    events = {0:'起点'}
    shots = {}

    def mark(t,label,name=None):
        if t is not None:
            events[t] = ' · '.join(filter(None,(events.get(t),label)))
            if name:
                shots[name] = t

    for s in segments:
        if s['x']>0:
            mark(next((i for i,r in enumerate(rows) if r['x']>=s['x']),None),s['name'])
    for t,v in switches:
        tick = round(t*1000/STEP_MS)
        if tick < max(len(rows),len(prior)):
            mark(tick,f'切换至 {v:.2f} m/s')
    for j,name in ((1,'前'),(3,'后')):
        point = clips[0]['report']['approach']['front' if j==1 else 'rear']
        t = point['first_tick']
        if t is not None:
            mark(t,f'右{name}轮'+('提前抬升' if point['early'] else '抬升'),'front' if j==1 else 'rear')
    transfer = [i for i,r in enumerate(rows) if -220<r['ahead'][3]<210 and r['hub'][3]>10.
                and r['load'][3]<=20. and r['lift'][3]>.05 and r['load'][1]>20.]
    if transfer:
        mark(max(transfer,key=lambda i:rows[i]['hub'][3]),'右前承重 · 右后抬轮','transfer')
    mark(stop-125,'上轮停滞判定窗口起点','window')
    mark(stop,'上轮卡住','failure')
    mark(next((i for i,r in enumerate(rows) if r['x']>=prior[-1]['x']+.5),None),'越过卡点 0.5 m','progress')
    evidence = {name:dict(time_s=t*STEP_MS/1000,new=rows[t] if t<len(rows) else None,
                          old=prior[t] if t<len(prior) else None) for name,t in shots.items()}
    return dict(shots=shots,evidence=evidence,events=[dict(tick=t,name=events[t]) for t in sorted(events)])


def paired(enc,key,reports,traces):
    if key not in ('mac','web'):
        raise ValueError('Unknown replay platform')
    mac = key=='mac'
    name,seed,speed = MAC if mac else WEB
    switches = speed_changes(speed) if mac else ()
    world = course(name,seed)
    archive = HERE/'results/relay'/('audit.json' if mac else 'web.json')
    past = json.loads(archive.read_bytes())['groups']['switches' if mac else 'independent']
    if not any(c['new']==reports['old'] for c in past['cases']):
        raise ValueError('The previous policy did not reproduce its archived audit')
    focus = next(g for g in world.pieces if g['name']==('low_3' if mac else 'rock_3'))
    clips = []
    for arm in ARMS:
        a = reports[arm]
        if ((a['name'],a['seed'],a['speed'])!=(name,seed,speed)
                or a.get('switches',[])!=[list(s) for s in switches]
                or a['layout']!=layout_hash(world.pieces)):
            raise ValueError('Test case or geometry changed')
        clips.append(clip(enc,traces[arm],a,focus,world.pieces))
    width = len(enc.ids)+sum(g['dynamic'] for g in world.pieces)
    a,b = (c['offset'] for c in clips)
    if enc.binary[a:a+28*width]!=enc.binary[b:b+28*width]:
        raise ValueError('Different initial poses')
    return dict(key=key,seed=seed,title='变速错台' if mac else '复合越野',platform='Mac' if mac else 'WASM',
                dt=STEP_MS,goal=world.goal,width=world.width,pieces=world.pieces,segments=world.segments,
                focus=focus['name'],request=speed,switches=switches,clips=clips,objects=width,
                ticks=max(c['report']['ticks'] for c in clips),**markers(clips,world.segments,switches))


def hashes(site):
    return dict(**relay_replay.hashes(),stride_sha256=digest(FILE),
                web_stride_sha256=digest(web_stride.FILE),web_relay_sha256=digest(web_stride.RELAY),
                controller_sha256=digest(site/'controller.json'),
                js_sha256={p.name:digest(p) for p in sorted(site.glob('*.js'))},
                mujoco_wasm_sha256=digest(site/'mujoco/mujoco.wasm'))


def player(enc,scenes,*,template='stride_player.html',matchup='Stride 与 Relay'):
    # Share the calibrated model, collision meshes, camera controls, playback
    # clock and WebGL setup with the original Quad and Traction players.
    base = (HERE/'robust_replay.html').read_text()
    engine = base[base.index('async function main()'):base.index(' const tile=')]
    engine += base[base.index(' const blur='):base.index(' for(const name of courses)for(const c of')]
    old = (HERE/'quad_player.html').read_text()
    shell = old[:old.index('<p>两车')]
    shell = shell.replace('越野场地','同场对比').replace('四腿独立控制',matchup)
    shell = shell.replace('<option value="side">侧视','<option value="left">左侧</option><option value="side">右侧特写')
    shell = shell.replace('max-width:1160px','max-width:1272px')
    shared = old[old.index('function text('):old.index('__ENGINE__')]
    render = old[old.index(' const {clips,ticks'):old.index(' const forceMax=')]
    render = render.replace("if(mode==='top')","if(mode==='side'||mode==='auto'){const z=mode==='side'?1:zoom(i);span=2.05-.54*z;dir=V(-.7+.5*z,mode==='auto'&&meta.front===0?3.8:-3.8,2.5-1.24*z)} if(mode==='top')")
    render = render.replace("if(mode==='side'){span=1.96;dir=V(-.12,-3.8,1.08)}",
                            "if(mode==='left'){span=1.96;dir=V(-.12,3.8,1.08)}")
    render = render.replace('const tone=b.dynamic?', 'const tone=b.name===meta.focus?0xf49a26:b.dynamic?')
    playback = old[old.index(' function pause('):old.index(' document.title=')]
    playback += old[old.index(' for(const event of meta.events)'):old.index(" $('detail').textContent")]
    js,license_text = renderer_files()
    meta = dict(dt=STEP_MS,meshes=enc.meshes,parts=enc.parts,scenes=scenes)
    return ((HERE/template).read_text().replace('__SHELL__',shell)
            .replace('__COMMON__',shared).replace('__RENDER__',render)
            .replace('__ENGINE__',engine).replace('__PLAYBACK__',playback)
            .replace('__THREE_LICENSE__',license_text.decode())
            .replace('__THREE_MODULE__',base64.b64encode(js).decode())
            .replace('__META__',json.dumps(meta,ensure_ascii=False,allow_nan=False,separators=(',',':')))
            .replace('__DATA__',base64.b64encode(gzip.compress(enc.binary,5,mtime=0)).decode()))


def demo(out,site):
    frozen = hashes(site)
    enc = Encoder()
    scenes = [paired(enc,'mac',*native()), paired(enc,'web',*browser(site))]
    if hashes(site)!=frozen:
        raise ValueError('Policy changed while recording')
    cases = {}
    for scene in scenes:
        a,b = (c['report'] for c in scene['clips'])
        cases[scene['key']] = dict(seed=scene['seed'],platform=scene['platform'],focus=scene['focus'],
                                   current=a,previous=b,shots=scene['shots'],events=scene['events'],evidence=scene['evidence'])
        print(scene['key'],a['audit']['terminal'],a['duration_s'],b['audit']['terminal'],b['duration_s'],flush=True)
    result = dict(**frozen,sample_ms=STEP_MS,leg_order=['FL','FR','RL','RR'],cases=cases)
    out.mkdir(exist_ok=True,parents=True)
    (out/HTML).write_text(player(enc,scenes))
    (out/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    return scenes


def schedule(index,scene):
    """Keep the entire run and slow down around the leading wheel and handoff."""
    end = scene['ticks']
    stops = set(scene['shots'].values()) | {end}
    stamps = set(range(0,end,23)) | {e['tick'] for e in scene['events']} | stops
    stamps.update(c['report']['ticks'] for c in scene['clips'])
    start = scene['shots'].get('front',scene['shots']['failure'])
    lo,hi = max(0,start-8),min(end,start+58)
    stamps.update(range(lo,hi+1,3))
    stamps.update(t+1 for t in stops if t<end)
    frames,delays = [],[]
    stamps = sorted(stamps)
    for i,t in enumerate(stamps):
        rate = 0 if t in stops else 1 if lo<=t<hi else 4
        frames.append([dict(index=index,tick=t),rate,f'f{index}-{t}'])
        next_ms = (stamps[i+1]-t)*STEP_MS if t!=end else 0
        hold = 1400 if t==end else 1000 if t==scene['shots']['failure'] else 640
        delays.append(max(20,round(next_ms/rate,-1)) if rate else max(hold,next_ms))
    return frames,delays


def capture(out,scenes,stills=False,*,html=HTML,gif=GIF,scheduler=schedule):
    frames,delays,shots = [],[],[]
    for index,scene in enumerate(scenes):
        prefix = scene['key']+'-'
        shots += [[dict(index=index,tick=t),0,prefix+name]
                  for name,t in (scene['shots']|{'result':scene['ticks']}).items()]
        if not stills:
            part,times = scheduler(index,scene)
            frames.extend(part)
            delays.extend(times)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp/'index.json').write_text(json.dumps(shots+frames))
        subprocess.run(['node','-e',quad.CAPTURE,str((out/html).resolve()),folder],check=True)
        for *_,name in shots:
            (out/(name+'.png')).write_bytes((tmp/(name+'.png')).read_bytes())
        if stills:
            return
        def picture(name):
            with Image.open(tmp/(name+'.png')) as image:
                return image.convert('RGB').resize((830,544),Image.Resampling.LANCZOS)
        sample = Image.new('RGB',(830,544*len(shots)))
        for i,(*_,name) in enumerate(shots):
            sample.paste(picture(name),(0,i*544))
        palette = sample.quantize(192,dither=Image.Dither.NONE)
        images = [picture(name).quantize(palette=palette,dither=Image.Dither.NONE) for *_,name in frames]
        images[0].save(out/gif,save_all=True,append_images=images[1:],loop=0,disposal=1,
                       duration=delays,optimize=True)
    with Image.open(out/gif) as g:
        if g.n_frames!=len(delays):
            raise ValueError('Missing GIF frames')
        for i,d in enumerate(delays):
            g.seek(i)
            if g.info['duration']!=d:
                raise ValueError('Frame timing mismatch')
    print(f'{len(delays)} frames, {(out/gif).stat().st_size/1e6:.2f} MB')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--site',type=Path,required=True)
    p.add_argument('--html-only',action='store_true')
    args = p.parse_args()
    scenes = demo(args.out,args.site)
    if not args.html_only:
        capture(args.out,scenes)
