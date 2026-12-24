"""Drive factory D1 meshes from two independent MuJoCo WASM traces per case.

python -m d1_mac.flow_replay OUT --site .mac-cache/site [--html-only]
"""
import argparse
import json
import math
from pathlib import Path

from . import range_replay, stride_replay as replay, support_replay, tempo_replay, web_flow
from .d435_run import digest
from .quad_audit import digest as layout_hash
from .quad_world import course
from .range_audit import TEST_TIMES
from .robust_replay import Encoder, HERE, STEP_MS
from .tempo_audit import TEST_CLOCK, changes


HTML, GIF = 'D1-Flow.html', 'D1-Flow.gif'
CASES = {
    **{f'speed{i}': ('quad_cross', 52101, i/10000) for i in (6075,6175,6325)},
    'split23': ('quad_split',56123,.64),
    'track24': ('quad_split',52124,.66),
}
SCHEDULES = {key:() for key in CASES}
SCHEDULES.update(split23=changes(.64,.55,TEST_TIMES),track24=changes(.66,.53,TEST_CLOCK))
# Fixed before selecting Flow. Use the previous 2.50 s stall test interval on
# both traces. For #52124 cover the third slowdown and subsequent acceleration.
WINDOWS = dict(speed6075=(769,894), speed6175=(754,879), speed6325=(739,864),
               split23=(526,651), track24=(459,646))


def browser(site,key):
    return replay.browser(site,driver=web_flow,request=CASES[key],switches=SCHEDULES[key])


def trials(folder,key):
    if key.startswith('speed'):
        return json.loads((folder/'web-approach.json').read_bytes())['offset']
    group = 'variable' if key=='track24' else 'generalize'
    return json.loads((folder/'web.json').read_bytes())['groups'][group]['cases']


def historical(key):
    match, = (r['new'] for r in trials(HERE/'results/range',key)
              if web_flow.key(r['new'])==(*CASES[key],SCHEDULES[key]))
    return match


def tracking(rows,frames,audit,clock):
    """Match the scorer exactly, including the first integrated sample after a switch."""
    target = audit['speed']
    switches = dict(clock)
    total = 0.
    for i,(r,f) in enumerate(zip(rows,frames,strict=True)):
        # Pose i follows a step commanded at i-1. The next command is shown
        # separately in the heading so the frame of each switch is unambiguous.
        target = switches.get(i-1,target)
        error = f['vx']-target
        if i>=50:
            total += error*error
        r.update(speed=f['vx'],target=target,error=error,
                 rmse=math.sqrt(total/(i-49)) if i>=50 else None,
                 progress=r['x']-rows[max(0,i-125)]['x'])
    velocities = [r['speed'] for r in rows[50:]]
    for value,field in [(rows[-1]['rmse'],'speed_rmse'),(min(velocities),'min_mps'),
                        (sum(velocities)/len(velocities),'mean_mps')]:
        if not math.isclose(value,audit[field],abs_tol=1.e-6):
            raise ValueError(f'Trace and audit disagree on {field}')


def propulsion(rows):
    """Recompute the two horizontal motion terms used in web_flow_train."""
    displacements = [r['x']-rows[i]['x'] for i,r in enumerate(rows[50:])]
    start = min(range(len(displacements)),key=displacements.__getitem__)
    return dict(rollback_m=sum(max(0.,rows[i]['x']-r['x']) for i,r in enumerate(rows[1:])),
                slowest_1s_m=displacements[start],begin_tick=start,end_tick=start+50)


def recovery(rows,begin,end):
    window = support_replay.support_window(rows,begin,end)
    # Velocities after integrated steps over [begin,end). No final-frame holds.
    samples = rows[begin+1:end+1]
    window.update(mean_progress_mps=window['progress_m']/(window['stop_s']-window['start_s']),
                  speed_rmse=math.sqrt(sum(s['error']**2 for s in samples)/len(samples)),
                  max_y_m=max(abs(r['y']) for r in rows[begin:end+1]),
                  below_005_mps_ms=sum(s['speed']<.05 for s in samples)*STEP_MS)
    return window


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
        mark(old['attitude']['yaw']['tick'],'上轮偏航峰值','yaw')
        mark(old['attitude']['y']['first_tick'],'上轮横偏超限')
    side = '右' if front else '左'
    mark(new['approach']['front']['first_tick'],'本轮'+side+'前轮抬升')
    mark(new['approach']['rear']['cross_tick'],'本轮'+side+'后轮越沿','rear')
    mark(old['attitude']['pitch']['tick'],'上轮俯仰峰值','pitch')
    if key=='track24':
        mark(old['attitude']['y']['tick'],'上轮最大横偏','deviation')
        mark(new['attitude']['y']['tick'],'本轮最大横偏','current')
    else:
        mark(len(prior)-1-125,'上轮停滞窗口起点')
        mark(len(prior)-1,'上轮卡住','failure')
        mark(next((i for i,r in enumerate(rows) if r['x']>=prior[-1]['x']+.5),None),
             '本轮越过卡点 0.5 m','progress')
    evidence = {name:dict(time_s=t*STEP_MS/1000,new=rows[t] if t<len(rows) else None,
                          old=prior[t] if t<len(prior) else None) for name,t in shots.items()}
    return dict(shots=shots,evidence=evidence,events=[dict(tick=t,name=events[t]) for t in sorted(events)])


def paired(enc,key,reports,traces):
    name,seed,speed = CASES[key]
    switches = SCHEDULES[key]
    clock = tempo_replay.ticks(switches)
    world = course(name,seed)
    if reports['old']!=historical(key):
        raise ValueError(f'{key} failed to reproduce the archived Range trial')
    split = name=='quad_split'
    focus = next(g for g in world.pieces if g['name']==('split_3' if split else 'rock_3'))
    front = int(focus['pos'][1]<0.)
    start,end = WINDOWS[key]
    # On a faster finish compare only the part where both traces have samples.
    end = min(end,*(len(traces[a])-1 for a in replay.ARMS))
    clips = []
    for arm in replay.ARMS:
        a = reports[arm]
        if web_flow.key(a)!=(*CASES[key],switches) or a['layout']!=layout_hash(world.pieces):
            raise ValueError('Test case or geometry changed')
        clip = replay.clip(enc,traces[arm],a,focus,world.pieces,front=front)
        report,rows = clip['report'],clip['rows']
        tracking(rows,traces[arm],a,clock)
        report['attitude'] = support_replay.attitude(rows)
        report['propulsion'] = propulsion(rows)
        report['handoff'] = recovery(rows,start,end)
        report['pitch_margin_deg'] = 12.-a['pitch_deg']
        if not split:
            # Compare one common window around the initial loss of heading.
            centre = next(i for i,r in enumerate(traces['old']) if r['q'][0]>=4.20)
            report['fourth_stone'] = recovery(rows,centre-37,centre+38)
        for label,field in [('pitch','pitch_deg'),('yaw','yaw_deg'),('roll','roll_deg'),('y','max_y_m')]:
            if not math.isclose(abs(report['attitude'][label]['peak']),a[field],abs_tol=1.e-6):
                raise ValueError(f'{label} peak disagrees with physics')
        for j,axle in ((front,'front'),(front+2,'rear')):
            approach = report['approach'][axle]
            i = next((t for t,r in enumerate(rows) if r['ahead'][j]<=0.),None)
            approach.update(cross_tick=i,
                            cross_hub_mm=rows[i]['hub'][j] if i is not None else None,
                            cross_load_n=rows[i]['load'][j] if i is not None else None)
        clips.append(clip)
    width = len(enc.ids)+sum(g['dynamic'] for g in world.pieces)
    a,b = (c['offset'] for c in clips)
    if enc.binary[a:a+28*width]!=enc.binary[b:b+28*width]:
        raise ValueError('Different initial poses')
    return dict(key=key,seed=seed,title='变速错台' if split else '复合越野',split=split,
                platform='WASM',dt=STEP_MS,goal=world.goal,
                width=world.width,pieces=world.pieces,segments=world.segments,
                focus=focus['name'],front=front,request=speed,switches=switches,clock=clock,
                clips=clips,objects=width,ticks=max(c['report']['ticks'] for c in clips),
                **markers(key,clips,clock,front))


def hashes(site):
    return dict(**range_replay.hashes(site),web_flow_sha256=digest(web_flow.FILE),
                observer_sha256=digest(HERE/'stride_record.mjs'))


def demo(out,site):
    frozen = hashes(site)
    enc = Encoder()
    scenes = []
    cases = {}
    for key in CASES:
        scene = paired(enc,key,*browser(site,key))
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
    (out/HTML).write_text(replay.player(enc,scenes,template='flow_player.html',matchup='Flow 与 Range'))
    (out/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    return scenes


def schedule(index,scene):
    """Slow down around lost propulsion while retaining both full trial outcomes."""
    lo,hi = WINDOWS[scene['key']]
    end = scene['ticks']
    stops = set(scene['shots'].values()) | {0,end,lo,hi}
    stamps = stops | {c['report']['ticks'] for c in scene['clips']}
    stamps.update(range(lo,hi,max(1,(hi-lo)//11)))
    stamps.update([lo-28,min(end,hi+42)])
    if not scene['split']:
        yaw = scene['shots']['yaw']
        stamps.update([yaw-28,yaw-14,yaw+16,yaw+30])
    frames,delays = [],[]
    stamps = sorted(stamps)
    for i,t in enumerate(stamps):
        rate = 0 if t in stops or t<lo or t>=hi else 1
        frames.append([dict(index=index,tick=t),rate,f'f{index}-{t}'])
        hold = 1400 if t in (end,scene['shots'].get('failure'),scene['shots'].get('deviation')) else 520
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
