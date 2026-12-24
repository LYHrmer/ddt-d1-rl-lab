"""Compare the Support and Tempo policies with native and WASM physics.

python -m d1_mac.support_replay OUT --site .mac-cache/site [--html-only]
"""
import argparse
import json
import math
from pathlib import Path

from . import stride_replay as replay, tempo_replay, web_support
from .d435_run import digest
from .quad_audit import digest as layout_hash
from .quad_world import course
from .robust_replay import Encoder, HERE, STEP_MS
from .tempo_audit import TEST_CLOCK, changes


HTML, GIF = 'D1-Support.html', 'D1-Support.gif'
CASES = {'mac': ('quad_cross', 52101, .60), 'web': ('quad_split', 52124, .66),
         'cross': ('quad_cross', 52101, .60)}
SCHEDULES = dict(mac=(), web=changes(.66, .53, TEST_CLOCK), cross=())
# A shared reference interval for both arms around the earlier policy's
# fourth rock (native and WASM) or its final split after deceleration.
WINDOWS = dict(mac=(330, 405), web=(459, 594), cross=(345, 420))


def native():
    from .support_audit import run
    return replay.native(request=CASES['mac'], switches=(), runner=run, flag='support')


def browser(site, key='web'):
    if key not in ('web', 'cross'):
        raise ValueError('Expected a WASM case')
    return replay.browser(site, driver=web_support, request=CASES[key], switches=SCHEDULES[key])


def attitude(rows):
    stats = {}
    for name, limit in [('pitch', 12.), ('roll', 12.), ('yaw', 15.), ('y', .20)]:
        values = [r[name] for r in rows]
        peak = max(range(len(rows)), key=lambda i: abs(values[i]))
        outside = [t for t,v in enumerate(values) if abs(v)>=limit]
        stats[name] = dict(peak=values[peak], tick=peak, limit=limit,
                           first_tick=outside[0] if outside else None,
                           outside_ms=sum(i<len(values)-1 for i in outside)*STEP_MS)
    return stats


def support_window(rows, begin, end):
    """Measure transfer on a fixed half-open interval without end-frame holds."""
    state = tempo_replay.handoff(rows, begin, end)
    samples = rows[begin:end]
    for label,j in [('front',0),('rear',2)]:
        longest = run = 0
        for row in samples:
            run = run+STEP_MS if sum(row['load'][j:j+2])<=20. else 0
            longest = max(longest,run)
        state[label+'_longest_unloaded_ms'] = longest
    state['per_wheel_unloaded_ms'] = [STEP_MS*sum(r['load'][j]<=20 for r in samples) for j in range(4)]
    state['peak_pitch_deg'] = max(abs(r['pitch']) for r in samples)
    state['peak_yaw_deg'] = max(abs(r['yaw']) for r in samples)
    return state


def markers(key, clips, clock):
    rows, prior = (c['rows'] for c in clips)
    new, old = (c['report'] for c in clips)
    events, shots = {0:'起点'}, {}

    def mark(t, label, name=None):
        if t is None:
            return
        events[t] = ' · '.join(filter(None,(events.get(t),label)))
        if name:
            shots[name] = t

    if clock:
        for i,(t,v) in enumerate(clock):
            if t<max(len(rows),len(prior)):
                mark(t,f'目标 {v:.2f} m/s','switch' if i==2 else None)
    else:
        mark(WINDOWS[key][0], '接近第 4 块松石')
    side = '右' if key=='web' else '左'
    mark(new['approach']['front']['first_tick'], '本轮'+side+'前轮抬升','front')
    mark(new['approach']['rear']['first_tick'], '本轮'+side+'后轮抬升','rear')
    mark(old['attitude']['yaw']['tick'], '上轮偏航峰值', 'yaw')
    pitch = old['attitude']['pitch']
    if key=='web':
        mark(pitch['first_tick'], '上轮俯仰超限')
        mark(pitch['tick'], '上轮俯仰峰值', 'failure')
        mark(next((i for i in range(pitch['tick'],len(prior)) if abs(prior[i]['pitch'])<12.), None),
             '上轮俯仰回落')
    else:
        mark(pitch['tick'], '上轮俯仰峰值', 'pitch')
        mark(len(prior)-1-125, '上轮停滞窗口起点')
        mark(len(prior)-1, '上轮卡住', 'failure')
    mark(new['attitude']['pitch']['tick'], '本轮俯仰峰值','current')
    evidence = {name:dict(time_s=t*STEP_MS/1000,new=rows[t] if t<len(rows) else None,
                          old=prior[t] if t<len(prior) else None) for name,t in shots.items()}
    return dict(shots=shots,evidence=evidence,events=[dict(tick=t,name=events[t]) for t in sorted(events)])


def paired(enc, key, reports, traces):
    name, seed, speed = CASES[key]
    switches = SCHEDULES[key]
    clock = tempo_replay.ticks(switches)
    world = course(name,seed)
    archive = HERE/'results/tempo'/('audit.json' if key=='mac' else 'web.json')
    past = json.loads(archive.read_bytes())['groups']['variable' if key=='web' else 'independent']
    if not any(c['new']==reports['old'] for c in past['cases']):
        raise ValueError('Tempo trajectory did not reproduce its archived audit')
    focus = next(g for g in world.pieces if g['name']==('split_3' if key=='web' else 'rock_3'))
    front = int(focus['pos'][1]<0.)
    clips = []
    for arm in replay.ARMS:
        a = reports[arm]
        if ((a['name'],a['seed'],a['speed'])!=(name,seed,speed)
                or a.get('switches',[])!=[list(s) for s in switches]
                or a['layout']!=layout_hash(world.pieces)):
            raise ValueError('Test case or geometry changed')
        clip = replay.clip(enc, traces[arm], a, focus, world.pieces, front=front)
        report = clip['report']
        report['attitude'] = attitude(clip['rows'])
        report['handoff'] = support_window(clip['rows'], *WINDOWS[key])
        for label, field in [('pitch','pitch_deg'),('yaw','yaw_deg'),('roll','roll_deg'),('y','max_y_m')]:
            if not math.isclose(abs(report['attitude'][label]['peak']), a[field], abs_tol=1.e-6):
                raise ValueError(f'{label} peak disagrees with physics')
        for j, axle in ((front,'front'),(front+2,'rear')):
            approach = report['approach'][axle]
            i = next((t for t,r in enumerate(clip['rows']) if r['ahead'][j]<=0.), None)
            approach.update(cross_tick=i, cross_hub_mm=clip['rows'][i]['hub'][j] if i is not None else None,
                            cross_load_n=clip['rows'][i]['load'][j] if i is not None else None)
        clips.append(clip)
    width = len(enc.ids)+sum(g['dynamic'] for g in world.pieces)
    a,b = (c['offset'] for c in clips)
    if enc.binary[a:a+28*width]!=enc.binary[b:b+28*width]:
        raise ValueError('Different initial poses')
    previous = clips[1]['report']
    if key=='web':
        if not previous['audit']['passed'] or previous['audit']['pitch_deg']<12.:
            raise ValueError('Missing historical pitch exceedance')
    elif previous['audit']['terminal']!='stall' or previous['advance_2_5_m']>=.04:
        raise ValueError('Incorrect historical stall window')
    return dict(key=key, seed=seed,title='变速错台' if key=='web' else '复合越野',
                platform='Mac' if key=='mac' else 'WASM',dt=STEP_MS,goal=world.goal,
                width=world.width,pieces=world.pieces,segments=world.segments,
                focus=focus['name'],front=front,request=speed,switches=switches,clock=clock,clips=clips,objects=width,
                ticks=max(c['report']['ticks'] for c in clips),**markers(key,clips,clock))


def hashes(site):
    from .support_policy import FILE
    return dict(**tempo_replay.hashes(site),support_sha256=digest(FILE),
                web_support_sha256=digest(web_support.FILE))


def demo(out, site):
    frozen = hashes(site)
    enc = Encoder()
    scenes = [paired(enc,key,*(native() if key=='mac' else browser(site,key))) for key in CASES]
    if hashes(site)!=frozen:
        raise ValueError('Policy changed while recording')
    cases = {}
    for scene in scenes:
        a,b = (c['report'] for c in scene['clips'])
        cases[scene['key']] = dict(seed=scene['seed'],platform=scene['platform'],focus=scene['focus'],
                                   front=scene['front'],clock=scene['clock'],current=a,previous=b,
                                   shots=scene['shots'],events=scene['events'],evidence=scene['evidence'])
        print(scene['key'],a['audit']['terminal'],a['duration_s'],b['audit']['terminal'],b['duration_s'],flush=True)
    result = dict(**frozen,sample_ms=STEP_MS,leg_order=['FL','FR','RL','RR'],cases=cases)
    out.mkdir(exist_ok=True,parents=True)
    (out/HTML).write_text(replay.player(enc,scenes,template='support_player.html',matchup='Support 与 Tempo'))
    (out/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    return scenes


def schedule(index, scene):
    """Traverse all three routes, slowing down at the fourth rock or high step."""
    end = scene['ticks']
    stops = set(scene['shots'].values()) | {end}
    lo,hi = WINDOWS[scene['key']]
    stamps = set(range(0,end,41)) | stops | {e['tick'] for e in scene['events']}
    stamps.update(c['report']['ticks'] for c in scene['clips'])
    stamps.update(range(lo,hi+1,9))
    frames,delays = [],[]
    stamps = sorted(stamps)
    for i,t in enumerate(stamps):
        rate = 0 if t in stops else 2 if lo<=t<hi else 6
        frames.append([dict(index=index,tick=t),rate,f'f{index}-{t}'])
        next_ms = (stamps[i+1]-t)*STEP_MS if t!=end else 0
        hold = 1350 if t==end else 1100 if t==scene['shots']['failure'] else 650
        delays.append(max(20,round(next_ms/rate,-1)) if rate else hold)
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
