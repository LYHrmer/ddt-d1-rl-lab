"""Paired OEM Lever replay. Measurements and camera poses are display-only.

    python -m d1_mac.lever_replay before
    python -m d1_mac.lever_replay /path/to/local/outputs
    node d1_mac/lever_replay_frames.cjs /path/to/local/outputs/D1-Lever.html /tmp/frames

The first command reproduces only the prior Span incidents. The other two
require sealed Lever results. No routine writes observations to the policy.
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
from .span_replay import Signals as SpanSignals, transitions, feedback, CHANNELS, HORIZON, PLAN_TICKS
from .p0_replay import archive, assets, compact
from .fetch_meshes import MESHES
from .d435_visual import DIGESTS


def old_cases(rows):
    """All rear hits, missed calf warnings and stops. Categories can overlap."""
    from .span_eval import read
    warnings = read('diagnostics')['groups']['all']['warnings']
    missed = {z['name']:z for z in warnings if z['actual']<.02 and z['air']>=.02}
    selected = {}
    for row in rows:
        v = row['runs']['span']
        name = row['scene']['name']
        parts = [c for c in v['contacts'] if c[1] in ('RL_foot','RR_foot')]
        stop = v['state']=='veto'
        if not (parts or name in missed or stop):
            continue
        warning = missed.get(name)
        selected[name] = dict(rear=bool(parts), index=parts[0][0] if parts else None,
            parts=[p[1] for p in parts], warning=warning, stop=stop, reason=v['reason'],
            noStop=row['runs']['no_stop']['state'], noStopFast=row['runs']['no_stop']['fast'])
    counts = [sum(bool(x[k]) for x in selected.values()) for k in ('rear','warning','stop')]
    if len(selected)!=46 or counts!=[25,6,16]:
        raise ValueError('Incomplete Span archive')
    return selected


def diagnose(row, prior):
    """Log the first native contact and its delay relative to centre crossing.

    The running estimator and action history remain untouched. All lengths
    tagged Mm are millimetres. 'times' and 'sinceRearExtension' are ms.
    'edge' names the nearer face for hits within 3 mm of the front or back
    rim. It is a geometric description, not a modified contact test.
    """
    from .span_eval import simulate
    scene = row['scene']
    z = row['runs']['span']
    hits,centre,previous = [],{},{}
    step = 0
    boundary = []

    def record(rig,actor,first):
        if not first:
            return
        p = rig.p
        m,d = p.m,p.d
        bars = [m.geom('barrier_'+str(i)).id for i in range(len(scene['sequence']))]
        original = rig.sensors.record
        velocity = d.qvel[:3].copy()

        def sample():
            nonlocal step
            for i,k in enumerate(bars):
                if d.xpos[p.b,0]>=d.geom_xpos[k,0]:
                    centre.setdefault(i,step)
            if not hits:
                for j,(l,h) in enumerate(d.contact.geom):
                    if l not in bars and h not in bars:
                        continue
                    k,link = (l,h) if l in bars else (h,l)
                    index = bars.index(k)
                    x = d.geom_xpos[k,0]
                    front,back = x-m.geom_size[k,0], x+m.geom_size[k,0]
                    top = d.geom_xpos[k,2]+m.geom_size[k,2]
                    point = d.contact[j].pos
                    hits.append(dict(step=step,centre=centre.get(index),part=m.body(m.geom_bodyid[link]).name,
                        bar=index,t=step*PHYSICS,nearMm=float((point[0]-front)*1e3),
                        farMm=float((back-point[0])*1e3),topMm=float((top-point[2])*1e3),
                        vel=float(velocity[0]),vz=float(velocity[2]),pitch=float(np.rad2deg(np.arcsin(-d.xmat[p.b,6]))),
                        gap=float(d.contact[j].dist*1000),phase=actor.axles.tolist(),stage=actor.stage,
                        offset=float(d.geom_xpos[link,0]-x),clear=float(d.geom_xpos[link,2]-top),
                        barrierVelocity=float((x-previous[k])/PHYSICS)))
                    break
            for k in bars:
                previous[k] = float(d.geom_xpos[k,0])
            velocity[:] = d.qvel[:3]
            step += 1

        def probe(plant,cmd):
            original(plant,cmd)
            sample()
        rig.sensors.record = probe
        boundary.append(sample)

    if json.loads(compact(simulate(scene,'span',record)))!=z:
        raise ValueError('Frozen Span replay differs from reference')
    # The last mj_forward may contain first contact at the command boundary.
    # Read it without logging another integration step or charging energy.
    boundary[0]()
    hit = hits[0] if hits else None
    item = dict(name=scene['name'],rear=prior['rear'],missedWarning=bool(prior['warning']),stop=z['reason'],
                hit=hit,state=z['state'],noStop=prior['noStop'])
    if prior['rear']:
        if not hit or [hit['bar'],hit['part']] not in z['contacts']:
            raise ValueError('Missing original contact')
        a = z['actions'][hit['bar']]
        elapsed = (hit['step']-hit['centre'])*2
        extension = a['t']+DT*a['extendRear'] if 'extendRear' in a else None
        face = 'near' if hit['nearMm']<3 else 'far' if hit['farMm']<3 else 'top'
        item.update(times=elapsed,prism=a['decision']['index'],rearPhase=hit['phase'][1],pitch=hit['pitch'],
                    vz=hit['vz'],edge=face,sinceRearExtension=round((hit['t']-extension)*1000) if extension is not None else None,
                    progress=round(hit['offset']*1000))
    return item


def before():
    from .span_eval import check,read
    check()
    rows = read('test')['rows'] + read('stress')['rows']
    cases = old_cases(rows)
    data = [diagnose(r,cases[r['scene']['name']]) for r in rows if r['scene']['name'] in cases]
    target = Path(__file__).parent/'results/lever/before.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if json.loads(target.read_text())!=data:
            raise ValueError('Recorded Span incident diagnostics changed')
    else:
        target.write_text(compact(data)+'\n')
    print('Reproduced',len(data),'archived Span routes.')


def validate_effect(entry,check_score=True):
    """Check the row shape and the choice as it appeared at decision time."""
    stage = entry['stage']
    count,width,score = {'brake':(3,4,3),'load':(7,17,10)}[stage]
    if not 0<=entry['index']<count:
        raise ValueError('Unrecognised Lever action')
    if 'pred' in entry:
        values = np.asarray(entry['pred'])
        if values.shape!=(count,width) or not np.isfinite(values).all():
            raise ValueError('Invalid action effect estimates')
        if check_score and np.max(values[:,score])-values[entry['index'],score]>1.e-6:
            raise ValueError('Selected effect differs from logged scores')


class Signals(SpanSignals):
    """Copy each action-effect forecast on the tick when it was emitted."""
    def __init__(self,rig):
        super().__init__(rig)
        self.effects = []

    def sample(self,frame,actor):
        super().sample(frame,actor)
        events = getattr(actor,'effects',[])
        for event in events[len(self.effects):]:
            if event['tick']!=round(frame['t']/DT)+1:
                raise ValueError('Effect clock drift')
            info = {k:v for k,v in event.items() if k!='x'}
            validate_effect(info,actor.variation=='lever')
            self.effects.append(json.loads(compact(info)))

    def finish(self,frames,saved):
        # Some control arms retain only the decision, without the raw scores.
        # Check exactly the same fields as the sealed evaluator.
        for key,entries in [('effects',self.effects),('plans',self.plans)]:
            for event,logged in zip(entries,saved.get(key,[]),strict=True):
                if 'pred' not in logged:
                    event.pop('pred',None)
        result = super().finish(frames,saved)
        if self.effects!=saved.get('effects',[]):
            raise ValueError('Recorded effects differ from sealed result')
        result['effectStages'] = Counter(z['stage'] for z in self.effects)
        return result


def simulate(scene,mode,trace):
    from .lever_eval import simulate as evaluate
    return evaluate(scene,mode,trace)


def measure_branch(record,choice,capture):
    """Reproduce one intervention. Never replace the planned observations.

    The paired sampler kept the exact intervention prefix and 13 observation
    channels every 120 ms. Check all of them against a fresh native run.
    """
    from .lever_trial import run
    episode = record['paired']
    branch = episode['runs'][choice]
    policy,feedback = [],[]

    def monitor(rig,actor,first):
        capture(rig,actor,first)
        if first:
            policy.append(actor)
        elif actor.effects:
            elapsed = actor.tick-actor.effects[0]['tick']
            if 0<elapsed<=144 and elapsed%6==0:
                feedback.append([actor.history[-1][k] for k in (0,1,3,4,6,10,14,18,22,11,15,19,23)])

    actual = run(record['scene'],('load',choice),'branch',monitor)
    event, = policy[0].effects
    if (event['x'],event['tick'],event['index'])!=(episode['x'],episode['tick'],choice):
        raise ValueError('Mismatched conditional action prefix')
    check = dict(state=actual['state'],fast=actual['fast'],peak=actual['peak'],contacts=actual['contacts'],
                 reason=actual['reason'],brake=actual['brake'],energy=actual['end']['joules'],
                 t=actual['end']['t'],gaps=actual['bodyMin'],recovery=actual['recovery'],
                 actions=[[v['t'],v['speed']] for v in actual['actions']],
                 centre=[v['speed'] for v in actual['rails']],feedback=np.asarray(feedback).round(7).tolist())
    if json.loads(compact(check))!=branch:
        raise ValueError('Branch result differs from recorded probe')
    return actual


def paired_choices():
    """Pick explanatory examples from the independent *sealed* probe only."""
    from .lever_eval import actor,read
    from .lever_value import choose,unpack
    from .lever_course import courses
    from .lever_fit import labels

    net = actor('lever')
    model = unpack(net)
    candidates = []
    for scene,episode in zip(courses('probe'),read('probe'),strict=True):
        if scene['name']!=episode['name'] or episode['anchor']!='load':
            raise ValueError('Unexpected intervention episode')
        if 'runs' not in episode:
            continue
        choice = choose(model,net,episode['x'],'load','lever')
        i = choice['index']
        if i==0:
            continue
        base,selected = episode['runs'][0],episode['runs'][i]
        values = [np.asarray(labels(run,episode['tick']),dtype=float) for run in (base,selected)]
        measured = [[float(x) if np.isfinite(x) else None for x in outcome] for outcome in values]
        forecast = dict(tick=episode['tick'],stage='load',index=i,pred=choice['pred'])
        validate_effect(forecast)
        sample = dict(event=forecast,measured=measured,
                      prefixSha256=sha256(compact(episode['x']).encode()).hexdigest())
        candidates.append((base,selected,dict(scene=scene,paired=episode,probe=sample)))
    # Post-evaluation display selection only. Include *all* regressions
    # against zero intervention. Show the second-barrier transfer in the
    # video and a median first-barrier change among paired completions.
    losses = [r for a,b,r in candidates if a['fast'] and not b['fast']]
    gains = [r for a,b,r in candidates if not a['fast'] and b['fast']]
    common = sorted(((a,b,r) for a,b,r in candidates if a['fast'] and b['fast']),
                    key=lambda u:u[1]['gaps'][0][1]-u[0]['gaps'][0][1])
    selected = []
    for r in sorted(losses,key=lambda x:x['scene']['name']!='lever_probe52'):
        a,b = r['probe']['measured']
        episode,idx = r['paired'],r['probe']['event']['index']
        transfer = (a[1] is not None and b[1] is not None and b[1]>a[1] and
                    any(k==1 and p in ('RL_foot','RR_foot') for k,p in episode['runs'][idx]['contacts']))
        r['probe']['transfer'] = transfer
        selected.append(('probe',r,'probe0',transfer))
    if common:
        selected.append(('probe',common[len(common)//2][2],'probe0',True))
    for i,r in enumerate(gains):
        selected.append(('probe',r,'probe0',i==0))
    return selected


def make(job):
    parts, (split, record, ref, film) = job
    scene, tracks, env = record['scene'], [], None
    probe = record.get('probe')
    for policy in (ref, 'probeAction' if probe else 'lever'):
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

        if probe:
            choice = 0 if policy=='probe0' else probe['event']['index']
            outcome = measure_branch(record,choice,capture)
            saved = json.loads(compact(outcome))
        else:
            outcome = simulate(scene,policy,capture)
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
        if policy=='lever':
            from .lever_review import warnings
            # Use the same post-run masks and collision labels as the review.
            report['warnings'] = warnings([record])
        if policy=='lever' and any(path is None or 'pred' not in event
                                  for path,event in zip(signals.paths,signals.plans)):
            raise ValueError('Missing Span paths or scores')
        if policy=='lever' and any('pred' not in event for event in saved['effects']):
            raise ValueError('Missing online Lever decision')
        report['wheels'], wheels = log.finish(plant, frames, scored)
        report['transitions'] = transitions(frames,report['wheels'])
        if saved['brake'] and not math.isclose(report['brakeStart'], saved['brake']['t'], abs_tol=1.e-8):
            raise ValueError('Brake command misaligned')
        tracks.append(dict(policy=policy, paths=signals.paths, frames=frames, wheels=wheels, seconds=frames[-1]['t'],
                           audit=report, **saved))
    left, right = (track['frames'] for track in tracks)
    if left[0]['poses'] != right[0]['poses'] or any(a['railX'] != b['railX'] for a,b in zip(left,right)):
        raise ValueError('Start or obstacle mismatch')
    if probe:
        tick = probe['event']['tick']
        if left[:tick-1]!=right[:tick-1] or left[tick-1]['sensor']!=right[tick-1]['sensor']:
            raise ValueError('A decision used a different sensor prefix')
    if record.get('prior'):
        first = tracks[0]['audit']['wheels']['firstContact']
        old = record['prior']['diagnosis']['hit']
        if bool(first)!=bool(old) or (old and (first['step'],first['body'])!=(old['step'],old['part'])):
            raise ValueError('Inconsistent archived contact time or body')
    moving = np.ptp([f['railX'] for f in left+right], axis=0).max() > 0.
    return dict(scene=scene, name=scene['name'], base=env, tracks=tracks, moving=bool(moving),
                split=split, film=film, probe=probe, prior=record.get('prior'),
                dataset={'test':'独立测试', 'stress':'加压测试',
                     'pair_stop':'连续越障制动专项', 'archive':'Span 历史回归', 'dev':'开发集','probe':'同状态单次干预'}[split])


def choose(rows):
    """Illustrate paired improvements and regressions. Keep all old incidents."""
    chosen,seen = [],set()
    independent = ('test','stress')

    def pick(ref,match,subset=independent,priority=lambda a,b,r:0):
        options = []
        for split,r in rows:
            name,runs = r['scene']['name'],r['runs']
            if split not in subset or name in seen or ref not in runs:
                continue
            args = (runs['lever'],runs[ref],r)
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
        return 2*any(t['stage']=='load' and t['index'] for t in a['effects'])+len(r['scene']['sequence'])

    def rear(r):
        return any(part in ('RL_foot','RR_foot') for _,part in r['contacts'])

    pick('span',lambda a,b,r:win(a,b,r) and rear(b),priority=timeline)
    from .lever_review import warnings
    misses = {w['name'] for w in warnings([r for split,r in rows if split in independent])
              if w['part']=='calf' and w['actual']<.020 and w['lower']>=.020}
    pick('no_stop',lambda a,b,r:loss(a,b,r) and a.get('reason')=='forecast',priority=timeline)
    pick('span',loss,priority=timeline)
    pick('span',lambda a,b,r:r['scene']['name'] in misses,priority=timeline)
    pick('span',common,priority=timeline)
    pick('span',win,priority=timeline)
    pick('rule',win,priority=timeline)
    pick('rule',loss,priority=timeline)
    pick('rule',common,priority=power)
    pick('span',lambda a,b,r:common(a,b,r) and power(a,b,r)<0,priority=lambda *x:-power(*x))
    pick('span',lambda a,b,r:a['brake'] and a['brake']['safe'],priority=timeline)
    pick('span',lambda a,b,r:a['contacts'] and b['contacts'] and contact_type(a)!=contact_type(b))
    pick('span',lambda a,b,r:a['state']=='fallen')
    controls = dict.fromkeys(k for split,r in rows if split=='test' for k in r['runs'])
    for ref in controls:
        if ref in ('lever','span','rule') or any(ref==p for _,_,p,_ in chosen):
            continue
        if not pick(ref,lambda a,b,r:a['fast']!=b['fast'],priority=timeline):
            pick(ref,common,priority=timeline)

    from .span_stop import stopped
    stops = ('pair_stop',)
    def safety(a,b,r):
        return 3*int(a.get('reason')=='forecast')+2*int(stopped(r,'lever',True))+int(not stopped(r,'span',True))

    pick('span',lambda a,b,r:stopped(r,'lever',True),stops,priority=safety)
    if not pick('no_stop',lambda a,b,r:stopped(r,'lever',True)!=stopped(r,'no_stop',True),stops,priority=safety):
        pick('no_stop',lambda a,b,r:a.get('reason')=='forecast',stops,priority=safety)
    pick('span',lambda a,b,r:not stopped(r,'lever',True),stops,priority=safety)
    archived = ('archive',)
    for name in ('span_stress1','span_stress67','span_stress104','span_stress57'):
        pick('span',lambda a,b,r:r['scene']['name']==name,archived)
    for match in (win,lambda a,b,r:not a['fast']):
        pick('span',lambda a,b,r:rear(b) and match(a,b,r),archived,priority=timeline)
    pick('span',lambda a,b,r:(r.get('prior') or {}).get('warning') and not rear(b),archived,priority=timeline)
    for split,r in rows:
        if r.get('prior') and r['scene']['name'] not in seen:
            chosen.append((split,r,'span',False))
    if {ref for _,_,ref,_ in chosen}!=set(controls)-{'lever'}:
        raise ValueError('Missing control comparison')
    return chosen


def write(out, records, bundle, lock):
    """Keep each comparison independently decodable on small machines."""
    from .lever_policy import OPTIONS
    source, license_text, parts = bundle
    player = Path(__file__).with_suffix('.html').read_text()
    manifest,blocks = [],[]
    for i,r in enumerate(records):
        manifest.append(dict(name=r['name'],dataset=r['dataset'],split=r['split'],
            policies=[t['policy'] for t in r['tracks']],prior=r['prior'],film=r['film'],
            warningMiss=any(w['actual']<.020 and w['lower']>=.020
                            for w in r['tracks'][1]['audit'].get('warnings',[])),
            outcomes=[dict(state=t['state'],fast=t['fast'],contacts=t['contacts'],
                           brake=t['brake'],audit=dict(stop=t['audit'].get('stop'))) for t in r['tracks']]))
        blocks.append(f'<script type="application/octet-stream" id="clip{i}">'
                      +archive(compact(r).encode())+'</script>')
    for token,value in [('__THREE_LICENSE__',license_text),('__RENDER__',source),
                        ('__MENU__',compact(manifest)),('__BANK__',compact(OPTIONS)),
                        ('__TRACES__','\n'.join(blocks))]:
        if player.count(token)!=1:
            raise ValueError('Replay template changed at '+token)
        player = player.replace(token,value)
    out.mkdir(exist_ok=True,parents=True)
    (out/'D1-Lever.html').write_text(player)
    metrics = dict(lock=lock,dt=DT,physicsDt=PHYSICS,clipMetres=MAX_RANGE,
                   limbOrder=LINKS,sensorOrder=CHANNELS,forecastDt=PLAN_TICKS*DT,
                   horizon=HORIZON,meshes=parts,vendorMounts=22,options=OPTIONS,
                   vendorSha256={k:v[1] for k,v in MESHES.items()},cameraSha256=DIGESTS,
                   htmlSha256=sha256(player.encode()).hexdigest(),
                   rows=[dict(prior=r['prior'],scene=r['scene'],dataset=r['dataset'],split=r['split'],
                              film=r['film'],probe=r['probe'],
                              tracks=[{k:v for k,v in t.items() if k not in ('frames','wheels','paths')}
                                      for t in r['tracks']]) for r in records])
    (out/'D1-Lever-metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    print('verified',len(records),'film',sum(r['film'] for r in records),flush=True)


def main(out):
    from .lever_eval import digest,read
    from .span_eval import read as prior
    lock = read('lock')
    if lock!=digest():
        raise ValueError('Sealed evaluation inputs changed')
    rows = []
    for split in ('test','stress','pair_stop','archive'):
        result = read(split)
        if result['lock']!=lock:
            raise ValueError('Inconsistent evaluation inputs')
        rows.extend((split,g) for g in result['rows'])
    history = prior('test')['rows'] + prior('stress')['rows']
    old = {r['scene']['name']:r for r in history}
    cases = old_cases(history)
    impacts = {r['name']:r for r in read('before')}
    if set(impacts)!=set(cases):
        raise ValueError('Missing historical diagnostics. Run before first.')
    for split,r in rows:
        name = r['scene']['name']
        if split=='archive' and name in cases:
            if r['scene']!=old[name]['scene'] or r['runs']['span']!=old[name]['runs']['span']:
                raise ValueError('Historical scene or Span result changed')
            r['prior'] = dict(cases[name],diagnosis=impacts[name])
    selected = choose(rows)
    if {g['scene']['name'] for _,g,_,_ in selected if g.get('prior')}!=set(cases):
        raise ValueError('Missing historical replay')
    # Open on a Span comparison even when there is no rear-foot win.
    first = next(i for i,(key,r,ref,film) in enumerate(selected)
                 if key in ('test','stress') and ref=='span')
    selected.insert(0,selected.pop(first))
    selected[1:1] = paired_choices()
    del rows,history,old
    print([(g['scene']['name'],ref,film) for _,g,ref,film in selected],flush=True)
    bundle = assets()
    records = []
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(make,[(bundle[2],item) for item in selected]):
            records.append(r)
            print('pair',len(records),len(selected),r['name'],flush=True)
    if lock!=digest():
        raise ValueError('Sealed evaluation inputs changed during replay')
    write(out,records,bundle,lock)


if __name__=='__main__':
    if sys.argv[1]=='before':
        before()
    else:
        main(Path(sys.argv[1]))
