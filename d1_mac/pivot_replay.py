"""Paired OEM Pivot replay. Measurements and camera poses are display-only.

    python -m d1_mac.pivot_replay before
    python -m d1_mac.pivot_replay /path/to/local/outputs
    node d1_mac/pivot_replay_frames.cjs /path/to/local/outputs/D1-Pivot.html /tmp/frames

The first command reproduces only the prior Lever incidents. The other two
require sealed Pivot results. No routine writes observations to the policy.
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
from .pivot_replay_before import old_cases,before


# Scale is a display reference only. It is never used to clip an action.
COMMANDS=[
    ('预压','预压','拍',1.72),
    ('前大腿','前大腿','rad',.165),('后大腿','后大腿','rad',.185),
    ('前膝','前膝','rad',.33),('后膝','后膝','rad',.39),
    ('前轮','前轮','rad/s',21.),('后轮','后轮','rad/s',21.),('转向差','转向','rad/s',1.4)
]


class Signals(SpanSignals):
    """Attach controller output to the first affected 20 ms interval."""
    def __init__(self,rig):
        super().__init__(rig)
        self.effects=[]
        self.stops=[]

    def sample(self,frame,actor):
        super().sample(frame,actor)
        if frame['mode']=='brake':
            if not hasattr(actor,'stop_speed'):raise ValueError('Missing stop target')
            frame['stopSpeed']=float(actor.stop_speed)
            if not np.isfinite(frame['stopSpeed']):raise ValueError('Bad stop target')
        log=getattr(actor,'stop_trace',[])
        if len(log)>len(self.stops):
            k,decrement,lean,rate=log[-1]
            if k!=round(frame['t']/DT)+1 or len(log)!=len(self.stops)+1:
                raise ValueError('Brake clock drift')
            if frame['mode']!='brake' or not np.isfinite(log[-1]).all():
                raise ValueError('Invalid active brake')
            self.stops.append(log[-1][:])
            frame['brakeOutput']=[decrement,lean,rate]
        events=getattr(actor,'effects',[])
        for e in events[len(self.effects):]:
            if e['tick']!=round(frame['t']/DT)+1:
                raise ValueError('Effect clock drift')
            self.effects.append(json.loads(compact({k:v for k,v in e.items() if k!='x'})))

    def finish(self,frames,saved,policy):
        for event,logged in zip(self.plans,saved.get('plans',[]),strict=True):
            if 'pred' not in logged:event.pop('pred',None)
        result=super().finish(frames,saved)
        if 'usage' in saved:
            from .pivot_trial import compact as summarize
            if saved.get('effects') or policy=='pivot':
                if summarize(self.effects)!=saved.get('effects'):
                    raise ValueError('Motor commands differ from sealed result')
            # Compute activity before rounding. Never reclassify a sub-display
            # correction as zero, or a brake evaluation as a motor intervention.
            usage={}
            for e in self.effects:
                validate_effect(e,policy)
                k=usage.setdefault(e['stage'],[0,0,0,0])
                k[0]+=1
                k[1]+=int(e['gate']==0)
                k[2]+=int(any(e['u']) or e['stage']=='brake' and e['index']!=0)
                k[3]+=int(e['gate']>0 and e['visible'])
            if usage!=saved['usage']:raise ValueError('Intervention counts changed')
        else:
            for event,logged in zip(self.effects,saved.get('effects',[]),strict=True):
                if 'pred' not in logged:event.pop('pred',None)
            if self.effects!=saved.get('effects',[]):
                raise ValueError('Legacy actions differ from sealed result')
        if policy=='pivot':
            n=round(saved['end']['t']/DT)
            if [row for row in self.stops if row[0]<=n]!=saved.get('stopTrace',[]):
                raise ValueError('Active brake differs from sealed audit')
        result['activeBrakingTicks']=len(self.stops)
        result['effectStages']=Counter(z['stage'] for z in self.effects)
        return result


def simulate(scene,mode,trace):
    from .pivot_eval import simulate as evaluate
    return evaluate(scene,mode,trace)


def validate_effect(e,policy):
    u,g=np.asarray(e['u']),e['gate']
    if u.shape!=(len(COMMANDS),) or not np.isfinite(u).all() or not 0<=g<=1:
        raise ValueError('Invalid continuous action')
    if g==0 and np.any(u):raise ValueError('Hold changed an actuator')
    if e['stage']=='brake':
        q=np.asarray(e['q'])
        if q.shape!=(3,) or not np.isfinite(q).all() or np.any(u):
            raise ValueError('Invalid braking log')
        if e['index'] not in range(3) or (e['index']==2)!=(e['option']==6):
            raise ValueError('Invalid braking option')
        if policy!='rule' and e['index']!=int(np.argmax(q[:2 if policy=='no_brake' else 3])):
            raise ValueError('Braking decision mismatch')
    elif e['stage'] not in ('load','flight','recover','approach'):
        raise ValueError('Unexpected actuator stage')


def measure_branch(record,choice,capture):
    """Replay one of the three sealed interventions from the same prefix."""
    from .pivot_trial import run
    from .pivot_data import read
    from .pivot_train import score
    old,scene=record['paired'],record['scene']
    observed=[]

    def trace(s,a,first):
        if first:observed.append(a)
        capture(s,a,first)

    net=dict(read('actor'),force=(old['anchor'],choice))
    r=run(scene,net,'branch',trace)
    a,=observed
    tick,x,j,anchor,h,adv=a.prefix
    if tick!=anchor or (tick,x+h,j,adv)!=(old['tick'],old['x'],old['launches'],old['adv']):
        raise ValueError('Paired decision context mismatch')
    at=[p for p in a.effects if p.get('anchor')==anchor]
    active=sum(any(p['u']) for p in at)
    if choice==0 and active:raise ValueError('Forced hold changed an actuator')
    check=dict(score(scene,r),n=len(r['actions']),gaps=r['bodyMin'],t=r['end']['t'],
               onset=at[0]['gate'],active=active,steps=len(at),first=at[0]['u'])
    if json.loads(compact(check))!=old['runs'][choice]:
        raise ValueError('Counterfactual branch differs from sealed run')
    return r


def paired_choices():
    """Contrast automatic selection with holding or bypassing value gating.

    Include losses, gains, and front/rear risk transfers in the interactive
    edition. Also show a comparison on shared completions for each anchor.
    These examples never enter the independent full-episode score.
    """
    from .pivot_course import courses
    from .pivot_data import read
    rows=[]
    for scene,entry in zip(courses('probe'),read('probe'),strict=True):
        if entry['name']!=scene['name']:raise ValueError('Probe order changed')
        if 'runs' not in entry:continue
        off,on,policy=entry['runs']
        # Distinguish choosing to leave the baseline intact from suppressing
        # a wheel command that the recurrent feedback actor would never make.
        choice=0 if policy['active'] else 1
        if policy['fast']==off['fast'] and policy['fast']!=on['fast']:choice=1
        ref=(off,on)[choice]
        if not policy['active'] and not ref['active']:continue
        rows.append((scene,entry,choice,ref,policy))
    selected=[]
    seen=set()

    def add(row,film=False):
        scene,entry,choice,ref,policy=row
        if entry['name'] in seen:return
        seen.add(entry['name'])
        event=dict(tick=entry['tick'],adv=entry['adv'])
        probe=dict(event=event,which=entry['anchor'],left=choice,right=2,
                   prefixSha256=sha256(compact(entry['x']).encode()).hexdigest(),
                   comparison=[{k:r[k] for k in ('onset','active','steps','first')} for r in (ref,policy)])
        record=dict(scene=scene,paired=entry,probe=probe)
        selected.append(('probe',record,'probe'+str(choice),film))

    def best(predicate,film=False):
        candidates=[row for row in rows if row[1]['name'] not in seen and predicate(*row[1:])]
        if candidates:
            def rank(row):
                a,b=row[-2:]
                return abs(a['reward']-b['reward'])
            add(max(candidates,key=rank),film)

    # A gain and a loss for each intervention. Do not force a reversal when
    # there isn't one. Shared successes then illustrate the energy trade-off.
    for i in (0,1):
        for ok in (False,True):
            best(lambda e,j,a,b:j==i and b['fast']==ok and a['fast']!=ok,True)
    for kind in ('first','next'):
        for i in (0,1):
            keep=sum(x[-1] for x in selected)<4 and not any(
                x[-1] and x[1]['probe']['which']==kind and x[1]['probe']['left']==i for x in selected)
            best(lambda e,j,a,b:e['anchor']==kind and i==j and a['fast'] and b['fast'],keep)
    for row in rows:
        a,b=row[-2:]
        if a['fast']!=b['fast'] or (a['contacts'] and b['contacts'] and contact_type(a)!=contact_type(b)):
            add(row)
    return selected


def make(job):
    parts, (split, record, ref, film) = job
    scene, tracks, env = record['scene'], [], None
    probe = record.get('probe')
    for policy in (ref, 'probeAction' if probe else 'pivot'):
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
            choice = probe['right'] if policy=='probeAction' else probe['left']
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
            if 'seconds' in hold:
                rig, controller = handles
                advance = rig.advance

                def monitor(*args):
                    fallen = advance(*args)
                    capture(rig,controller,False)
                    return fallen

                rig.advance = monitor
                result = sustain(rig,controller,outcome)
                if result!=hold or not math.isclose(frames[-1]['t']-saved['end']['t'],hold['seconds']-2,abs_tol=1.e-8):
                    raise ValueError('Sustained stop differs from sealed audit')
                energy = rig.sensors.energy.snapshot()['batteryJ']
                scored = dict(saved,end=dict(saved['end'],joules=energy))
                stop.update(continued=True,joules=energy)
                if hold['state']=='collision':
                    # A delayed collision is part of the 6 s hold test only.
                    # Keep the original 2 s outcome in the evaluated record.
                    if not rig.sensors.collision:raise AssertionError('Delayed collision missing')
                    if log.hit is None:
                        log.sample(plant)
                        log.samples.pop()
                    hit=log.hit
                    if not hit or hit['step']*PHYSICS<saved['end']['t']:
                        raise ValueError('Invalid delayed contact')
                    scored.update(state='collision',contacts=[[hit['index'],hit['body']]])
        report = audit(frames)
        if stop is not None:
            report['stop'] = stop
        report['choices'] = check_choices(frames,saved)
        report['signals'] = signals.finish(frames,saved,policy)
        if policy=='pivot' and any(path is None or 'pred' not in event
                                  for path,event in zip(signals.paths,signals.plans,strict=True)):
            raise ValueError('Missing Span path or score table')
        report['wheels'], wheels = log.finish(plant, frames, scored)
        report['transitions'] = transitions(frames,report['wheels'])
        if saved['brake'] and not math.isclose(report['brakeStart'], saved['brake']['t'], abs_tol=1.e-8):
            raise ValueError('Brake command misaligned')
        # Actuator traces retain full precision only in the HTML. The
        # machine-readable metrics carry the unmodified official logs.
        actuator=signals.effects if 'usage' in saved else None
        tracks.append(dict(policy=policy, paths=signals.paths, actuator=actuator, frames=frames, wheels=wheels, seconds=frames[-1]['t'],
                           audit=report, **saved))
    left, right = (track['frames'] for track in tracks)
    if left[0]['poses'] != right[0]['poses'] or any(a['railX'] != b['railX'] for a,b in zip(left,right)):
        raise ValueError('Start or obstacle mismatch')
    if probe:
        tick = probe['event']['tick']
        before=lambda r:[e for e in r['actuator'] if e['tick']<tick]
        if before(tracks[0])!=before(tracks[1]) or left[tick-1]['poses']!=right[tick-1]['poses']:
            raise ValueError('Actions or poses differed before branch')
        if left[:tick-1]!=right[:tick-1] or left[tick-1]['sensor']!=right[tick-1]['sensor']:
            raise ValueError('A decision used a different sensor prefix')
    if record.get('prior'):
        first = tracks[0]['audit']['wheels']['firstContact']
        old = record['prior']['diagnosis']['hit']
        if bool(first)!=bool(old) or (old and (first['step'],first['index'],first['body'])!=(old['step'],old['bar'],old['part'])):
            raise ValueError('Inconsistent archived contact time or body')
    moving = np.ptp([f['railX'] for f in left+right], axis=0).max() > 0.
    return dict(scene=scene, name=scene['name'], base=env, tracks=tracks, moving=bool(moving),
                split=split, film=film, probe=probe, prior=record.get('prior'),
                dataset={'test':'独立测试', 'stress':'加压测试',
                     'pair_stop':'连续越障制动专项', 'archive':'Lever 历史回归', 'dev':'开发集','probe':'同状态动作对照'}[split])


def choose(rows):
    """Publish every Lever failure and a mix of independent results.

    This is a descriptive reel, not an estimate of the success probability.
    Use distinct routes, retain losses, and give each comparison its own clip.
    """
    from .span_stop import stopped
    chosen,seen=[],set()
    independent=('test','stress')

    def pick(ref,match,subset=independent,*,film=False,priority=lambda a,b,r:0):
        entries=[]
        for split,r in rows:
            name,runs=r['scene']['name'],r['runs']
            if split not in subset or name in seen or ref not in runs:continue
            args=runs['pivot'],runs[ref],r
            if match(*args):entries.append((priority(*args),split,r))
        if not entries:return False
        _,split,r=max(entries,key=lambda v:v[0])
        chosen.append((split,r,ref,film))
        seen.add(r['scene']['name'])
        return True

    def win(a,b,r):return a['fast'] and not b['fast']
    def loss(a,b,r):return b['fast'] and not a['fast']
    def shared(a,b,r):return a['fast'] and b['fast']
    def saving(a,b,r):return b['end']['joules']-a['end']['joules']
    def score(a,b,r):return len(r['scene']['sequence'])
    def missed(a):return bool(a['contacts'] and a['contacts'][0][0]>=len(a['actions']))

    # New matched runs, with both gain and loss when they exist.
    if not pick('lever',lambda a,b,r:win(a,b,r) and missed(b),film=True,priority=score):
        pick('lever',win,film=True,priority=score)
    pick('lever',loss,film=True,priority=score)
    pick('lever',shared,film=True,priority=score)
    pick('lever',lambda a,b,r:shared(a,b,r) and saving(a,b,r)>0,film=True,priority=saving)
    pick('lever',lambda a,b,r:shared(a,b,r) and saving(a,b,r)<0,priority=lambda *x:-saving(*x))
    pick('lever',lambda a,b,r:a['state']=='fallen')
    pick('lever',lambda a,b,r:missed(a))
    pick('lever',lambda a,b,r:a['contacts'] and b['contacts'] and contact_type(a)!=contact_type(b))

    controls=next(r['runs'] for split,r in rows if split=='test')
    for ref in controls:
        if ref in ('pivot','lever'):continue
        priority=ref in ('rule','direct','constant')
        useful=pick(ref,loss,film=priority,priority=score)
        gained=pick(ref,win,film=priority and not useful,priority=score)
        if not (useful or gained):
            if not pick(ref,shared,film=priority,priority=score):
                pick(ref,lambda *args:True,film=priority,priority=score)

    def safe(r,arm):
        return stopped(r,arm,True)

    def brake(a,b,r):
        return 2*int(a['reason']=='forecast')+int(safe(r,'pivot')!=safe(r,'lever'))

    def late(run):
        return run.get('state')=='collision' and run.get('seconds',0)>2.

    for ok in (True,False):
        pick('lever',lambda a,b,r:safe(r,'pivot')==ok,('pair_stop',),film=True,priority=brake)
    pick('lever',lambda a,b,r:any(late(r['holds'][k]) for k in ('pivot','lever')),('pair_stop',))
    stopping=next(r['runs'] for split,r in rows if split=='pair_stop')
    for arm in stopping:
        if arm in ('pivot','lever'):continue
        def rank(a,b,r):
            return (int(safe(r,'pivot')!=safe(r,arm)),int(late(r['holds'][arm])),
                    int(a['reason']=='forecast'),int(b['reason']=='forecast'))
        pick(arm,lambda a,b,r:True,('pair_stop',),priority=rank)

    # Honesty checks on the previous independently evaluated cases.
    for group in ('missed','fall'):
        for ok in (True,False):
            pick('lever',lambda a,b,r:(r.get('prior') or {}).get(group) and a['fast']==ok,
                 ('archive',),film=True,priority=score)
    for group in ('rear','calf','front'):
        pick('lever',lambda a,b,r:(r.get('prior') or {}).get(group) and not r['prior']['missed'],
             ('archive',),film=group=='rear',priority=lambda a,b,r:int(a['fast']))
    for split,r in rows:
        if r.get('prior') and r['scene']['name'] not in seen:
            chosen.append((split,r,'lever',False))
            seen.add(r['scene']['name'])
    if {ref for split,_,ref,_ in chosen if split in independent}!=set(controls)-{'pivot'}:
        raise ValueError('Missing control comparison')
    if {ref for split,_,ref,_ in chosen if split=='pair_stop'}!=set(stopping)-{'pivot'}:
        raise ValueError('Missing control comparison')
    for split in independent:
        if not any(k==split for k,*_ in chosen):
            pick('lever',lambda *args:True,(split,),priority=score)
    return chosen


def write(out, records, bundle, lock):
    """Keep each comparison independently decodable on small machines."""
    source, license_text, parts = bundle
    player = Path(__file__).with_suffix('.html').read_text()
    manifest,blocks = [],[]
    for i,r in enumerate(records):
        manifest.append(dict(name=r['name'],dataset=r['dataset'],split=r['split'],
            policies=[t['policy'] for t in r['tracks']],prior=r['prior'],film=r['film'],
            outcomes=[dict(state=t['state'],fast=t['fast'],contacts=t['contacts'],
                           brake=t['brake'],audit=dict(stop=t['audit'].get('stop'))) for t in r['tracks']]))
        blocks.append(f'<script type="application/octet-stream" id="clip{i}">'
                      +archive(compact(r).encode())+'</script>')
    for token,value in [('__THREE_LICENSE__',license_text),('__RENDER__',source),
                        ('__MENU__',compact(manifest)),('__BANK__',compact(COMMANDS)),
                        ('__TRACES__','\n'.join(blocks))]:
        if player.count(token)!=1:
            raise ValueError('Replay template changed at '+token)
        player = player.replace(token,value)
    out.mkdir(exist_ok=True,parents=True)
    (out/'D1-Pivot.html').write_text(player)
    metrics = dict(lock=lock,dt=DT,physicsDt=PHYSICS,clipMetres=MAX_RANGE,
                   limbOrder=LINKS,sensorOrder=CHANNELS,forecastDt=PLAN_TICKS*DT,
                   horizon=HORIZON,meshes=parts,vendorMounts=22,correctionOrder=COMMANDS,
                   vendorSha256={k:v[1] for k,v in MESHES.items()},cameraSha256=DIGESTS,
                   htmlSha256=sha256(player.encode()).hexdigest(),
                   rows=[dict(prior=r['prior'],scene=r['scene'],dataset=r['dataset'],split=r['split'],
                              film=r['film'],probe=r['probe'],
                              tracks=[{k:v for k,v in t.items() if k not in ('frames','wheels','paths','actuator')}
                                      for t in r['tracks']]) for r in records])
    (out/'D1-Pivot-metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    print('verified',len(records),'film',sum(r['film'] for r in records),flush=True)


def main(out):
    from .pivot_eval import digest,read
    from .lever_eval import read as prior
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
            if r['scene']!=old[name]['scene'] or r['runs']['lever']!=old[name]['runs']['lever']:
                raise ValueError('Historical scene or Lever result changed')
            r['prior'] = dict(cases[name],diagnosis=impacts[name])
    selected = choose(rows)
    if {g['scene']['name'] for _,g,_,_ in selected if g.get('prior')}!=set(cases):
        raise ValueError('Missing historical replay')
    # Open on a Lever comparison even when there is no intervention win.
    first = next(i for i,(key,r,ref,film) in enumerate(selected)
                 if key in ('test','stress') and ref=='lever')
    selected.insert(0,selected.pop(first))
    selected[1:1] = paired_choices()
    if sum(item[-1] for item in selected)<12:
        for i,(split,row,ref,film) in enumerate(selected):
            if not film and split in ('test','stress','pair_stop','archive'):
                selected[i]=(split,row,ref,True)
                if sum(item[-1] for item in selected)==12:break
    if not 12<=sum(item[-1] for item in selected)<=18:
        raise AssertionError('Unexpected reel length')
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
