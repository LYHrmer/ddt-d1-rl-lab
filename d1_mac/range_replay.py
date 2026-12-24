"""Synchronize two native and four WASM pairs for the Range replay.

python -m d1_mac.range_replay OUT --site .mac-cache/site [--html-only]
"""
import argparse
import json
import math
from pathlib import Path

from . import stride_replay as replay, support_replay, tempo_replay, web_range
from .d435_run import digest
from .quad_audit import digest as layout_hash
from .quad_world import course
from .robust_replay import Encoder, HERE, STEP_MS
from .support_audit import SHIFT_CLOCK
from .tempo_audit import TEST_CLOCK, changes


HTML, GIF = 'D1-Range.html', 'D1-Range.gif'
CASES = {
    'mac58': ('quad_cross',52101,.58),
    'mac62': ('quad_cross',52101,.62),
    'split22': ('quad_split',54122,.65),
    'split23': ('quad_split',54123,.65),
    'cross23': ('quad_cross',54123,.54),
    'pitch24': ('quad_split',52124,.66),
}
SCHEDULES = dict(mac58=(), mac62=(), split22=changes(.65,.54,SHIFT_CLOCK),
                 split23=changes(.65,.54,SHIFT_CLOCK), cross23=changes(.54,.65,SHIFT_CLOCK),
                 pitch24=changes(.66,.53,TEST_CLOCK))
# Compare the two controllers over the *same* part of the old approach:
# the fourth stone, the rear crossing of step four or the last braking phase.
WINDOWS = dict(mac58=(345,420), mac62=(323,398), split22=(480,595),
               split23=(480,595), cross23=(350,425), pitch24=(459,594))


def native(key):
    from .range_audit import run
    if not key.startswith('mac'):
        raise ValueError('Expected a native case')
    return replay.native(request=CASES[key], switches=(), runner=run, flag='use_range')


def browser(site,key):
    if key.startswith('mac'):
        raise ValueError('Expected a WASM case')
    return replay.browser(site,driver=web_range,request=CASES[key],switches=SCHEDULES[key])


def historical(key):
    archive = HERE/'results/support'
    if key.startswith('mac'):
        trials = json.loads((archive/'approach.json').read_bytes())['mac']
    else:
        group = 'variable' if key=='pitch24' else 'shifted'
        trials = json.loads((archive/'web.json').read_bytes())['groups'][group]['cases']
    return next(c['new'] for c in trials if
                (c['new']['name'],c['new']['seed'],c['new']['speed'])==CASES[key])


def markers(key,clips,clock,front):
    rows,prior = (c['rows'] for c in clips)
    new,old = (c['report'] for c in clips)
    events,shots = {0:'起点'},{}

    def mark(t,label,name=None):
        if t is None:
            return
        events[t] = ' · '.join(filter(None,(events.get(t),label)))
        if name:
            shots[name] = t

    for t,v in clock:
        if t<max(len(rows),len(prior)):
            mark(t,f'目标 {v:.2f} m/s')
    if CASES[key][0]=='quad_cross':
        mark(WINDOWS[key][0],'接近第 4 块松石')
    side = '右' if front else '左'
    mark(new['approach']['front']['first_tick'],'本轮'+side+'前轮抬升')
    mark(new['approach']['rear']['first_tick'],'本轮'+side+'后轮抬升')
    mark(new['approach']['rear']['cross_tick'],'本轮'+side+'后轮越沿','rear')
    mark(old['attitude']['yaw']['tick'],'上轮偏航峰值','yaw')
    pitch = old['attitude']['pitch']
    mark(pitch['first_tick'],'上轮俯仰超限')
    if key=='pitch24':
        mark(pitch['tick'],'上轮俯仰峰值','failure')
    else:
        if pitch['tick']!=len(prior)-1:
            mark(pitch['tick'],'上轮俯仰峰值','pitch')
        if old['audit']['terminal']=='stall':
            mark(len(prior)-1-125,'上轮停滞窗口起点')
            mark(len(prior)-1,'上轮卡住','failure')
        else:
            mark(len(prior)-1,'上轮失稳终止','failure')
    mark(new['attitude']['pitch']['tick'],'本轮俯仰峰值','current')
    evidence = {name:dict(time_s=t*STEP_MS/1000,new=rows[t] if t<len(rows) else None,
                          old=prior[t] if t<len(prior) else None) for name,t in shots.items()}
    return dict(shots=shots,evidence=evidence,events=[dict(tick=t,name=events[t]) for t in sorted(events)])


def paired(enc,key,reports,traces):
    name,seed,speed = CASES[key]
    switches = SCHEDULES[key]
    clock = tempo_replay.ticks(switches)
    world = course(name,seed)
    if reports['old']!=historical(key):
        raise ValueError(f'{key} failed to reproduce the archived Support trial')
    split = name=='quad_split'
    focus = next(g for g in world.pieces if g['name']==('split_3' if split else 'rock_3'))
    front = int(focus['pos'][1]<0.)
    clips = []
    for arm in replay.ARMS:
        a = reports[arm]
        if ((a['name'],a['seed'],a['speed'])!=CASES[key]
                or a.get('switches',[])!=[list(s) for s in switches]
                or a['layout']!=layout_hash(world.pieces)):
            raise ValueError('Test case or geometry changed')
        clip = replay.clip(enc,traces[arm],a,focus,world.pieces,front=front)
        report = clip['report']
        report['attitude'] = support_replay.attitude(clip['rows'])
        report['pitch_margin_deg'] = 12.-a['pitch_deg']
        report['handoff'] = support_replay.support_window(clip['rows'],*WINDOWS[key])
        for label,field in [('pitch','pitch_deg'),('yaw','yaw_deg'),('roll','roll_deg'),('y','max_y_m')]:
            if not math.isclose(abs(report['attitude'][label]['peak']),a[field],abs_tol=1.e-6):
                raise ValueError(f'{label} peak disagrees with physics')
        for j,axle in ((front,'front'),(front+2,'rear')):
            approach = report['approach'][axle]
            i = next((t for t,r in enumerate(clip['rows']) if r['ahead'][j]<=0.),None)
            approach.update(cross_tick=i,
                            cross_hub_mm=clip['rows'][i]['hub'][j] if i is not None else None,
                            cross_load_n=clip['rows'][i]['load'][j] if i is not None else None)
        clips.append(clip)
    width = len(enc.ids)+sum(g['dynamic'] for g in world.pieces)
    a,b = (c['offset'] for c in clips)
    if enc.binary[a:a+28*width]!=enc.binary[b:b+28*width]:
        raise ValueError('Different initial poses')
    return dict(key=key,seed=seed,title='变速错台' if split else '复合越野',split=split,
                platform='Mac' if key.startswith('mac') else 'WASM',dt=STEP_MS,goal=world.goal,
                width=world.width,pieces=world.pieces,segments=world.segments,
                focus=focus['name'],front=front,request=speed,switches=switches,clock=clock,
                clips=clips,objects=width,ticks=max(c['report']['ticks'] for c in clips),
                **markers(key,clips,clock,front))


def hashes(site):
    from .range_policy import FILE
    return dict(**support_replay.hashes(site),range_sha256=digest(FILE),
                web_range_sha256=digest(web_range.FILE))


def demo(out,site):
    frozen = hashes(site)
    enc = Encoder()
    scenes = []
    cases = {}
    for key in CASES:
        capture = native(key) if key.startswith('mac') else browser(site,key)
        scene = paired(enc,key,*capture)
        scenes.append(scene)
        a,b = (c['report'] for c in scene['clips'])
        cases[key] = dict(seed=scene['seed'],platform=scene['platform'],focus=scene['focus'],
                          front=scene['front'],clock=scene['clock'],current=a,previous=b,
                          shots=scene['shots'],events=scene['events'],evidence=scene['evidence'])
        print(key,a['audit']['terminal'],a['duration_s'],b['audit']['terminal'],b['duration_s'],flush=True)
    if hashes(site)!=frozen:
        raise ValueError('Policy changed while recording')
    result = dict(**frozen,sample_ms=STEP_MS,leg_order=['FL','FR','RL','RR'],cases=cases)
    out.mkdir(exist_ok=True,parents=True)
    (out/HTML).write_text(replay.player(enc,scenes,template='range_player.html',matchup='Range 与 Support'))
    (out/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    return scenes


def schedule(index,scene):
    """Summarize six paired runs, with close-up samples over each handoff."""
    lo,hi = WINDOWS[scene['key']]
    end = scene['ticks']
    stops = set(scene['shots'].values()) | {0,end,lo,hi}
    stamps = stops | {c['report']['ticks'] for c in scene['clips']}
    stamps.update(range(lo,hi,max(1,(hi-lo)//12)))
    # Give a context frame on each side of the detailed interval.
    stamps.update([lo-28,min(end,hi+42)])
    frames,delays = [],[]
    stamps = sorted(stamps)
    for i,t in enumerate(stamps):
        rate = 0 if t in stops or t<lo or t>=hi else 1
        frames.append([dict(index=index,tick=t),rate,f'f{index}-{t}'])
        hold = 1200 if t in (end,scene['shots']['failure']) else 520
        delays.append((stamps[i+1]-t)*STEP_MS if rate else hold)
    return frames,delays


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--site',type=Path,required=True)
    p.add_argument('--html-only',action='store_true')
    args = p.parse_args()
    scenes = demo(args.out,args.site)
    if not args.html_only:
        replay.capture(args.out,scenes,html=HTML,gif=GIF,scheduler=schedule)
