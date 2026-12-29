"""Offline OEM replay of Span and paired controls after the evaluation is sealed.

    python -m d1_mac.span_replay /path/to/local/outputs
    node d1_mac/span_replay_frames.cjs /path/to/local/outputs/D1-Span.html /tmp/frames

The policy does not receive the simulation, diagnostics or future references.
The player renders recorded predictions, never a fit to future observations.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from .axis_replay import DT, audit, body
from .prism_replay import PHYSICS, MAX_RANGE, LINKS, LimbLog, decision, check_choices, contact_type
from .p0_replay import archive, assets, compact
from .fetch_meshes import MESHES
from .d435_visual import DIGESTS

PLAN_TICKS = 6
HORIZON = 24
CHANNELS = ['roll','pitch','yaw','gyroX','gyroY','gyroZ','forward','lateral'] + [
    f'{side}_{part}' for side in ('FL','FR','RL','RR') for part in ('hip','thigh','knee','wheelRadPerSec')]


def feedback(est):
    """Sample the same state estimator that feeds the controller."""
    from .span_policy import sensors
    x = sensors(est.speed,est.rot,est.gyro,est.q,est.rate,(float(est.travel[1]),float(est.velocity[1])))
    return np.asarray(x,dtype=float).reshape(len(CHANNELS)).tolist()


class Signals:
    """Record the latest 50 Hz packet. Image updates can correct state before control.

    Without a new exposure the packet is the preceding integration boundary.
    On exposure the existing image function runs once and the updated sensor
    packet is logged as a copy. Never request an extra exposure for plotting.
    """

    def __init__(self, rig):
        self.paths = []
        self.plans = []
        self.picture = None
        self.packet = None
        self.shots = []
        image = rig.image

        def record():
            view = image()
            self.packet = feedback(rig.est)
            self.picture = dict(ok=bool(view))
            if view:
                for key in ('distance','front','height','depth','landing'):
                    self.picture[key] = view.get(key)
            return view
        rig.image = record

    def sample(self, frame, actor):
        if hasattr(actor,'arm_span') and not np.array_equal(self.packet,actor.history[-1]):
            raise ValueError('Recorded sensor packet differs from controller input')
        frame['sensor'] = self.packet
        frame['image'] = self.picture
        frame['verified'] = bool(actor.verified)
        frame['seen'] = len(actor.seen)
        frame['bank'] = len(getattr(actor,'bank',[]))
        frame['preview'] = len(actor.preview)
        frame['event'] = len(actor.events)-1 if actor.start is not None else None
        if self.picture is not None:
            self.shots.append((frame['t'], self.picture['ok']))
        self.picture = None
        # Copy once, on the very tick that produced a new trajectory.
        plans = getattr(actor,'plans',[])
        while len(self.plans)<len(plans):
            value = plans[len(self.plans)]
            if value['tick']!=round(frame['t']/DT)+1:
                raise ValueError('Forecast clock drift')
            info = {k:v for k,v in value.items() if k not in ('x','path')}
            self.plans.append(json.loads(compact(info)))
            path = value.get('path')
            if path is None:
                self.paths.append(None)
                continue
            if value.get('pred') is not None:
                table = np.asarray(value['pred'],dtype=float)
                if table.shape!=(7,15) or not np.isfinite(table).all() or not 0<=value['index']<7:
                    raise ValueError('Corrupt plan candidates')
            x = np.asarray(path,dtype=float)
            if x.shape!=(HORIZON,len(CHANNELS)) or not np.isfinite(x).all():
                raise ValueError('Incomplete or non-finite forecast')
            self.paths.append(x.tolist())

    def finish(self, frames, saved):
        if self.plans!=saved.get('plans',[]):
            raise ValueError('Live forecast differs from sealed decision')
        if not all(len(f['sensor'])==len(CHANNELS) for f in frames[:-1]):
            raise ValueError('Missing sensor packet')
        report = []
        for event,path in zip(self.plans,self.paths):
            if path is None:
                continue
            start = event['tick']-1
            steps = [start+(i+1)*PLAN_TICKS for i in range(HORIZON)]
            valid = [i for i in steps if i<len(frames)-1]
            # These errors describe the actual subsequent rollout. Later
            # re-planning can change it. Do not fill after termination.
            err = None
            if valid:
                ref = np.asarray([frames[i]['sensor'] for i in valid])
                err = np.mean(abs(ref-np.asarray(path[:len(valid)])),axis=0).tolist()
            report.append(dict(tick=event['tick'],valid=len(valid),mae=err))
        return dict(exposures=len(self.shots),detections=sum(ok for t,ok in self.shots),
                    forecasts=report)


def transitions(frames, timing):
    """Identify inter-obstacle flights after the episode, solely for navigation."""
    windows = []
    for landing in timing['landings']:
        touch = landing['step']
        lift = touch-landing['airMs']//2
        # Identify the obstacle crossed in flight, not a later neighbouring
        # one. Ignore hops over terrain that do not pass a barrier.
        before = frames[max(0,lift//10)]
        after = frames[min(len(frames)-1,(touch+9)//10)]
        for i,(a,b) in enumerate(zip(before['railX'][:-1],after['railX'][:-1])):
            if before['x']<=a and after['x']>=b:
                windows.append(dict(first=i,next=i+1,lift=lift,touch=touch))
    return windows


def simulate(scene, mode, trace):
    from .span_eval import simulate as evaluate
    return evaluate(scene, mode, trace)


def make(job):
    parts, (split, record, ref, film) = job
    scene, tracks, env = record['scene'], [], None
    for policy in (ref, 'span'):
        frames, bars, handles = [], [], []
        ids = start = log = plant = signals = None

        def capture(s, actor, first):
            nonlocal env, ids, start, log, plant, signals
            p, model = s.p, s.p.m
            if first:
                handles.extend((s,actor))
                plant, start = p, p.d.time
                snapshot = s.snapshot()
                current = {k: snapshot[k] for k in ('course','profile','width','goal','boxes','surfaces')}
                if env is not None and env != current:
                    raise ValueError('Environment mismatch')
                env = current
                ids = np.flatnonzero((model.geom_group == 2) &
                                     (model.geom_type == mj.mjtGeom.mjGEOM_MESH))
                vendor = [i for i in ids if not model.body(model.geom_bodyid[i]).name.startswith('d435')]
                if len(vendor) != 22 or len(set(model.geom_dataid[vendor])) != 11:
                    raise ValueError('Missing D1 manufacturer mesh or mount')
                if len(ids) != parts or any(b['kind'] != 'hurdle' for b in current['boxes']):
                    raise ValueError('Unexpected collision scene')
                bars.extend(model.geom('barrier_' + str(i)).id for i in range(len(current['boxes'])))
                log = LimbLog(s, bars)
                signals = Signals(s)
            else:
                # The completed integration interval reveals the decision at its start.
                frames[-1].update(decision(p, actor))
                signals.sample(frames[-1],actor)
            signals.packet = feedback(s.est)
            t = len(frames)*DT
            if abs(p.d.time-start-t) > 1.e-8:
                raise ValueError('Control clock drift')
            energy = log.meter.snapshot()['batteryJ']
            power = (energy-frames[-1]['energy'])/DT if frames else 0.
            frames.append(dict(body(s, ids, bars, t), energy=energy, power=power))
            if first and frames[-1]['poses'] != snapshot['poses']:
                raise ValueError('Visual pose order differs from the D1 assembly')

        outcome = simulate(scene, policy, capture)
        saved = record['runs'][policy]
        if abs(outcome['end']['joules']-saved['end']['joules']) >= 1.e-7:
            raise ValueError('Energy mismatch')
        outcome['end']['joules'] = saved['end']['joules']
        if json.loads(compact(outcome)) != saved:
            raise ValueError(f"Replay drift for {scene['name']} / {policy}")
        if any(abs(frames[-1][key]-saved['end'][key]) > 1.e-8 for key in ('x','y','t')):
            raise ValueError('Terminal pose or timing mismatch')
        # Freeze the two-second score above. For sustained stops continue
        # the same latched controller via the official four-second audit.
        # Record actual poses, never synthesize stationary frames.
        stop = None
        scored = saved
        if split=='pair_stop':
            from .span_stop import stopped, sustain
            hold = record['holds'][policy]
            stop = dict(strict=stopped(record,policy,True),hold=hold,continued=False)
            if hold['held']:
                rig, controller = handles
                advance = rig.advance

                def monitor(*args):
                    fallen = advance(*args)
                    capture(rig,controller,False)
                    return fallen

                rig.advance = monitor
                result = sustain(rig,controller,outcome)
                if result!=hold or not math.isclose(frames[-1]['t']-saved['end']['t'],4.,abs_tol=1.e-8):
                    raise ValueError('Sustained stop differs from sealed audit')
                energy = rig.sensors.energy.snapshot()['batteryJ']
                scored = dict(saved,end=dict(saved['end'],joules=energy))
                stop.update(continued=True,joules=energy)
        report = audit(frames)
        if stop is not None:
            report['stop'] = stop
        report['choices'] = check_choices(frames,saved)
        report['signals'] = signals.finish(frames,saved)
        if policy=='span' and any(path is None or 'pred' not in event
                                  for path,event in zip(signals.paths,signals.plans)):
            raise ValueError('Missing Span paths or scores')
        report['wheels'], wheels = log.finish(plant, frames, scored)
        report['transitions'] = transitions(frames,report['wheels'])
        if saved['brake'] and not math.isclose(report['brakeStart'], saved['brake']['t'], abs_tol=1.e-8):
            raise ValueError('Brake command misaligned')
        tracks.append(dict(policy=policy, paths=signals.paths, frames=frames, wheels=wheels, seconds=frames[-1]['t'],
                           audit=report, **saved))
    left, right = (track['frames'] for track in tracks)
    if left[0]['poses'] != right[0]['poses'] or any(a['railX'] != b['railX'] for a,b in zip(left,right)):
        raise ValueError('Start or obstacle mismatch')
    moving = np.ptp([f['railX'] for f in left+right], axis=0).max() > 0.
    return dict(scene=scene, name=scene['name'], base=env, tracks=tracks, moving=bool(moving),
                split=split, film=film, prior=record.get('prior'),
                dataset={'test':'独立测试', 'stress':'加压测试',
                     'pair_stop':'连续越障制动专项', 'archive':'Prism 历史回归', 'dev':'开发集'}[split])


def old_cases(rows):
    """Keep the full historical set, including unresolved failures."""
    selected = {}
    for r in rows:
        run = r['runs']['prism']
        index,part = run['contacts'][0] if run['contacts'] else (None,None)
        if index is not None and index>=len(run['actions']):
            label = 'missed'
        elif run['state']=='fallen':
            label = 'fall'
        elif part in ('RL_calf','RR_calf'):
            label = 'calf'
        else:
            continue
        selected[r['scene']['name']] = dict(group=label,index=index,part=part,reason=run['reason'])
    if Counter(v['group'] for v in selected.values())!={'missed':15,'fall':5,'calf':3}:
        raise ValueError('Incomplete historical cohort')
    return selected


def choose(rows):
    """Use outcomes to illustrate successes and failures, never to estimate rates."""
    chosen,seen = [],set()
    independent = ('test','stress')

    def pick(ref,match,subset=independent,priority=lambda a,b,r:0):
        options = []
        for split,r in rows:
            name,runs = r['scene']['name'],r['runs']
            if split not in subset or name in seen or ref not in runs:
                continue
            args = (runs['span'],runs[ref],r)
            if match(*args):
                options.append((priority(*args),split,r))
        if options:
            score,split,r = max(options,key=lambda x:x[0])
            chosen.append((split,r,ref,True))
            seen.add(r['scene']['name'])
            return True
        return False

    def win(a,b,r):
        return a['fast'] and not b['fast']

    def loss(a,b,r):
        return b['fast'] and not a['fast']

    def common(a,b,r):
        return a['fast'] and b['fast'] and len(r['scene']['sequence'])>1

    def power(a,b,r):
        return b['end']['joules']-a['end']['joules']

    def timeline(a,b,r):
        return len({e['stage'] for e in a.get('plans',[])})+len(r['scene']['sequence'])

    pick('prism',win,priority=timeline)
    pick('prism',loss,priority=timeline)
    pick('prism',common,priority=timeline)
    pick('rule',win,priority=timeline)
    pick('rule',loss,priority=timeline)
    pick('rule',common,priority=power)
    pick('prism',lambda a,b,r:common(a,b,r) and power(a,b,r)<0,priority=lambda *x:-power(*x))
    pick('prism',lambda a,b,r: a['brake'] and a['brake']['safe'],priority=timeline)
    pick('prism',lambda a,b,r: a['contacts'] and b['contacts'] and contact_type(a)!=contact_type(b))
    pick('prism',lambda a,b,r: a['state']=='fallen')
    controls = dict.fromkeys(k for split,r in rows if split=='test' for k in r['runs'])
    for ref in controls:
        if ref in ('span','prism','rule'):
            continue
        if not pick(ref,lambda a,b,r:a['fast']!=b['fast'],priority=timeline):
            pick(ref,common,priority=timeline)
    from .span_stop import stopped
    stops = ('pair_stop',)
    def safety(a,b,r):
        return 3*int(a.get('reason')=='forecast')+2*int(stopped(r,'span',True))+int(not stopped(r,'prism',True))

    pick('prism',lambda a,b,r:stopped(r,'span',True),stops,priority=safety)
    if not pick('no_stop',lambda a,b,r:stopped(r,'span',True)!=stopped(r,'no_stop',True),stops,priority=safety):
        pick('no_stop',lambda a,b,r:a.get('reason')=='forecast',stops,priority=safety)
    pick('prism',lambda a,b,r:not stopped(r,'span',True),stops,priority=safety)
    archived = ('archive',)
    for name in ('prism_test29','prism_test89','prism_stress103'):
        pick('prism',lambda a,b,r:r['scene']['name']==name,archived)
    for kind,match in (('missed',win),('missed',lambda a,b,r:not a['fast']),('fall',lambda a,b,r:True)):
        pick('prism',lambda a,b,r:(r.get('prior') or {}).get('group')==kind and match(a,b,r),archived,
             priority=timeline)
    for split,r in rows:
        if r.get('prior') and r['scene']['name'] not in seen:
            chosen.append((split,r,'prism',False))
    if {ref for _,_,ref,_ in chosen}!=set(controls)-{'span'}:
        raise ValueError('Missing control comparison')
    return chosen


def write(out, records, bundle, lock):
    source, license_text, parts = bundle
    s = Path(__file__).with_suffix('.html').read_text()
    for token, value in [('__THREE_LICENSE__',license_text), ('__RENDER__',source),
                         ('__TRACES__',archive(compact(records).encode()))]:
        if s.count(token) != 1:
            raise ValueError('Replay template changed at ' + token)
        s = s.replace(token,value)
    out.mkdir(exist_ok=True,parents=True)
    (out/'D1-Span.html').write_text(s)
    metrics = dict(lock=lock, dt=DT, physicsDt=PHYSICS, clipMetres=MAX_RANGE,
                   limbOrder=LINKS, sensorOrder=CHANNELS, forecastDt=PLAN_TICKS*DT,
                   horizon=HORIZON, meshes=parts, vendorMounts=22,
                   vendorSha256={k:v[1] for k,v in MESHES.items()}, cameraSha256=DIGESTS,
                   htmlSha256=sha256(s.encode()).hexdigest(),
                   rows=[dict(prior=r['prior'],scene=r['scene'], dataset=r['dataset'],split=r['split'],film=r['film'],
                              tracks=[{k:v for k,v in t.items() if k not in ('frames','wheels','paths')}
                                      for t in r['tracks']]) for r in records])
    (out/'D1-Span-metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    print('verified',len(records),'film',sum(r['film'] for r in records),flush=True)


def main(out):
    from .span_eval import digest, read
    from .prism_eval import read as prior
    lock = read('lock')
    if lock != digest():
        raise ValueError('Sealed evaluation inputs changed')
    rows = []
    for split in ('test','stress','pair_stop','archive'):
        result = read(split)
        if result['lock'] != lock:
            raise ValueError('Inconsistent evaluation inputs')
        rows.extend((split,g) for g in result['rows'])
    history = prior('test')['rows'] + prior('stress')['rows']
    scenes = {r['scene']['name']:r['scene'] for r in history}
    cases = old_cases(history)
    for split,r in rows:
        name = r['scene']['name']
        if split=='archive' and name in cases:
            if r['scene']!=scenes[name]:
                raise ValueError('Historical scene mismatch')
            r['prior'] = cases[name]
    selected = choose(rows)
    if {g['scene']['name'] for _,g,_,_ in selected if g.get('prior')}!=set(cases):
        raise ValueError('Missing historical replay')
    print([(g['scene']['name'],ref,film) for _,g,ref,film in selected],flush=True)
    bundle = assets()
    with ProcessPoolExecutor(3) as pool:
        records = list(pool.map(make, [(bundle[2], item) for item in selected]))
    if lock != digest():
        raise ValueError('Sealed evaluation inputs changed during replay')
    write(out, records, bundle, lock)


if __name__=='__main__':
    main(Path(sys.argv[1]))
