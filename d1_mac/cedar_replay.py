"""Paired OEM Cedar replay. Measurements and camera poses are display-only.

    python -m d1_mac.cedar_replay before
    python -m d1_mac.cedar_replay /path/to/local/outputs
    node d1_mac/cedar_replay_frames.cjs /path/to/local/outputs/D1-Cedar.html /tmp/frames

The first command reproduces only the prior Pivot incidents. The other two
require sealed Cedar results. No routine writes observations to the policy.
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
from .cedar_replay_before import old_cases,before
from .cedar_replay_motor import ServoLog,ORDER
from .pivot_replay import Signals as PreviousSignals, COMMANDS as PIVOT_COMMANDS


# Scale is a display reference only. It is never used to clip an action.
COMMANDS=[
    ('前大腿','前大腿','rad',.036),('后大腿','后大腿','rad',.05),
    ('前膝','前膝','rad',.071),('后膝','后膝','rad',.092),
    ('前轮','前轮','rad/s',10.),('后轮','后轮','rad/s',10.),
    ('转向差','转向','rad/s',1.5),('左右膝差','左右膝差','rad',.023)
]


class Signals(SpanSignals):
    """Sample every motor update. The Cedar actor has no Span trajectory."""
    def __init__(self,rig):
        super().__init__(rig)
        self.effects=[]
        self.stops=[]

    def sample(self,frame,actor):
        if actor.plans:raise ValueError('Unexpected Span plan')
        frame.update(sensor=self.packet,image=self.picture,verified=bool(actor.verified),
                     seen=len(actor.seen),bank=len(actor.bank),preview=len(actor.preview),
                     event=len(actor.events)-1 if actor.start is not None else None)
        if self.picture is not None:self.shots.append((frame['t'],self.picture['ok']))
        self.picture=None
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
        e=actor.effects[-1]
        if len(actor.effects)!=len(self.effects)+1 or e['tick']!=round(frame['t']/DT)+1:
            raise ValueError('Missing or misaligned 50 Hz action')
        issued=np.asarray(e['issued'])
        diff=issued-np.asarray(e['base'])
        axle=diff.reshape(2,2,4).mean(1)
        side=np.array([-1.,1.,-1.,1.])
        u=np.r_[axle[:,1],axle[:,2],axle[:,3],np.mean(side*diff[:,3]),np.mean(side*diff[:,2])]
        if not np.array_equal(u,e['u']) or e['limited']!=int(np.sum(abs(e['raw']-u)>1.e-5)):
            raise ValueError('Effective action differs from issued targets')
        if (not 0<=e['gate']<=1 or len(e['q'])!=2 or e['index'] not in (0,1,2) or
                e['stage'] not in ('cruise','load','push','tuck','extend','recover','brake')):
            raise ValueError('Invalid control signal')
        self.effects.append(json.loads(compact({k:e[k] for k in
            ('tick','stage','gate','lead','pre','visible','index','q','raw','u','limited')})))

    def finish(self,frames,saved,policy):
        from .cedar_trial import compact as compress,summarize
        report=super().finish(frames,saved)
        n=round(saved['end']['t']/DT)
        scored=self.effects[:n]
        if len(self.effects)!=len(frames)-1 or summarize(scored)!=saved['usage']:
            raise ValueError('Issued motor counts differ from sealed run')
        if policy=='cedar':
            if compress(scored)!=saved['effects']:raise ValueError('Issued targets changed')
            if [z for z in self.stops if z[0]<=n]!=saved['stopTrace']:
                raise ValueError('Brake trace changed')
        report['activeBrakingTicks']=len(self.stops)
        report['effectStages']=Counter(z['stage'] for z in self.effects)
        return report


def simulate(scene,mode,trace):
    from .cedar_eval import simulate as evaluate
    return evaluate(scene,mode,trace)


def measure_branch(record,choice,capture):
    """Verify the recurrent memory and every 16-channel command before forking."""
    from .cedar_probe import branch
    old=record['paired']
    result,actor=branch(record['scene'],choice,capture)
    tick=old['tick']
    prefix=[actor.before,[v['issued'] for v in actor.effects[:tick-1]]]
    if (actor.before!=[tick,old['x'],old['h']] or
            sha256(json.dumps(prefix).encode()).hexdigest()!=old['sha']):
        raise ValueError('Intervention prefix differs from sealed log')
    window=[{k:v[k] for k in ('tick','stage','gate','u','q')} for v in actor.effects[tick-1:tick+15]]
    if window!=old['windows'][choice] or not 1<=len(window)<=16:
        raise ValueError('Intervention window differs from sealed log')
    if choice==0 and any(v['gate'] for v in window):raise ValueError('Disabled gate was open')
    if json.loads(compact(result))!=old['runs'][choice]:
        raise ValueError('Intervention result changed')
    return result


def paired_choices():
    """Show changing outcomes and paired successes. No impact on full runs."""
    from .cedar_data import read
    from .cedar_course import courses
    candidates=[]
    seen=set()
    selected=[]
    for scene,entry in zip(courses('probe'),read('probe'),strict=True):
        if scene!=entry['scene'] or scene['name']!=entry['name']:
            raise ValueError('Probe order changed')
        if 'runs' not in entry:continue
        for j in (0,1):
            if entry['windows'][j]==entry['windows'][2]:continue
            candidates.append((entry,j,entry['runs'][j],entry['runs'][2]))

    def summarize(window):
        return dict(onset=window[0]['gate'],steps=len(window),
                    active=sum(any(abs(v)>1.e-6 for v in e['u']) for e in window))

    def add(row,film=False):
        entry,j,a,b=row
        if entry['name'] in seen:return
        seen.add(entry['name'])
        probe=dict(event=dict(tick=entry['tick']),left=j,right=2,prefixSha256=entry['sha'],
                   comparison=[summarize(entry['windows'][k]) for k in (j,2)])
        selected.append(('probe',dict(scene=entry['scene'],paired=entry,probe=probe),'probe'+str(j),film))

    def best(predicate,film):
        choices=[item for item in candidates if item[0]['name'] not in seen and predicate(*item[1:])]
        if choices:
            def impact(row):
                e,j,a,b=row
                return (abs(a['peak']-b['peak']),abs(a['end']['joules']-b['end']['joules']))
            add(max(choices,key=impact),film)

    for i in (0,1):
        for ok in (False,True):
            best(lambda j,a,b:j==i and b['fast']==ok and a['fast']!=ok,True)
    for item in candidates:
        a,b=item[2:]
        if a['fast']!=b['fast'] or (a['contacts'] and b['contacts'] and contact_type(a)!=contact_type(b)):
            add(item)
    for i in (0,1):
        best(lambda j,a,b:j==i and a['fast'] and b['fast'],sum(x[-1] for x in selected)<4)
    if not selected and candidates:add(candidates[0],True)
    return selected


def make(job):
    parts, (split, record, ref, film) = job
    scene, tracks, env = record['scene'], [], None
    probe = record.get('probe')
    for policy in (ref, 'probeAction' if probe else 'cedar'):
        frames, bars, handles = [], [], []
        ids = start = log = plant = signals = motor = None

        def capture(s, actor, first):
            nonlocal env, ids, start, log, plant, signals, motor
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
                cedar = hasattr(actor,'mode_c')
                signals = Signals(s) if cedar else PreviousSignals(s)
                motor = ServoLog(s,actor if cedar else None)
            else:
                # The completed integration interval reveals the decision at its start.
                frames[-1].update(decision(p, actor))
                signals.sample(frames[-1],actor)
                motor.sample(frames[-1])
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
        report['servo'] = motor.finish(frames)
        recorded=record.get('audit',{}).get(policy)
        if split in ('test','stress') and policy in ('cedar','no_timing'):
            report['flight']=motor.flight(saved['actions'])
            if report['flight']!=recorded['flight']:raise ValueError('Physical takeoff times changed')
        if split in ('test','stress') and policy in ('cedar','additive'):
            # Cross-check two independent measurement implementations. One
            # samples at the policy boundary, the other inside the drive.
            measured=report['servo']
            for k,index in [('requested',0),('zeroed',1),('adjusted',5),('changed',6),('saturated',8)]:
                if recorded['stats'][index]!=measured[k]:raise ValueError('Drive mismatch '+k)
            if recorded['peak']!=measured['peak']:raise ValueError('Torque peak mismatch')
        if stop is not None:
            report['stop'] = stop
        report['choices'] = check_choices(frames,saved)
        report['signals'] = signals.finish(frames,saved,'rule' if policy=='old_rule' else policy)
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
        tracks.append(dict(policy=policy, continuous=isinstance(signals,Signals), paths=signals.paths, actuator=actuator, frames=frames, wheels=wheels, seconds=frames[-1]['t'],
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
                     'pair_stop':'连续越障制动专项', 'archive':'Pivot 历史回归', 'dev':'开发集','probe':'同状态动作对照'}[split])


def choose(rows):
    """Publish every Pivot failure and a mix of independent results.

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
            args=runs['cedar'],runs[ref],r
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
    if not pick('pivot',lambda a,b,r:win(a,b,r) and missed(b),film=True,priority=score):
        pick('pivot',win,film=True,priority=score)
    pick('pivot',loss,film=True,priority=score)
    pick('pivot',shared,film=True,priority=score)
    pick('pivot',lambda a,b,r:shared(a,b,r) and saving(a,b,r)>0,film=True,priority=saving)
    pick('pivot',lambda a,b,r:shared(a,b,r) and saving(a,b,r)<0,priority=lambda *x:-saving(*x))
    pick('pivot',lambda a,b,r:a['state']=='fallen')
    pick('pivot',lambda a,b,r:missed(a))
    pick('pivot',lambda a,b,r:a['contacts'] and b['contacts'] and contact_type(a)!=contact_type(b))

    controls=next(r['runs'] for split,r in rows if split=='test')
    for ref in controls:
        if ref in ('cedar','pivot'):continue
        priority=ref in ('rule','frozen_gate','additive')
        useful=pick(ref,loss,film=priority,priority=score)
        gained=pick(ref,win,film=priority and not useful,priority=score)
        if not (useful or gained):
            if not pick(ref,shared,film=priority,priority=score):
                pick(ref,lambda *args:True,film=priority,priority=score)

    def safe(r,arm):
        return stopped(r,arm,True)

    def brake(a,b,r):
        return 2*int(a['reason']=='forecast')+int(safe(r,'cedar')!=safe(r,'pivot'))

    def late(run):
        return run.get('state')=='collision' and run.get('seconds',0)>2.

    for ok in (True,False):
        pick('pivot',lambda a,b,r:safe(r,'cedar')==ok,('pair_stop',),film=True,priority=brake)
    pick('pivot',lambda a,b,r:any(late(r['holds'][k]) for k in ('cedar','pivot')),('pair_stop',))
    stopping=next(r['runs'] for split,r in rows if split=='pair_stop')
    for arm in stopping:
        if arm in ('cedar','pivot'):continue
        def rank(a,b,r):
            return (int(safe(r,'cedar')!=safe(r,arm)),int(late(r['holds'][arm])),
                    int(a['reason']=='forecast'),int(b['reason']=='forecast'))
        pick(arm,lambda a,b,r:True,('pair_stop',),priority=rank)

    # Honesty checks on the previous independently evaluated cases.
    for group in ('missed','fall'):
        for ok in (True,False):
            pick('pivot',lambda a,b,r:(r.get('prior') or {}).get(group) and a['fast']==ok,
                 ('archive',),film=True,priority=score)
    for group in ('rear','calf','front'):
        pick('pivot',lambda a,b,r:(r.get('prior') or {}).get(group) and not r['prior']['missed'],
             ('archive',),film=group=='rear',priority=lambda a,b,r:int(a['fast']))
    for split,r in rows:
        if r.get('prior') and r['scene']['name'] not in seen:
            chosen.append((split,r,'pivot',False))
            seen.add(r['scene']['name'])
    if {ref for split,_,ref,_ in chosen if split in independent}!=set(controls)-{'cedar'}:
        raise ValueError('Missing control comparison')
    if {ref for split,_,ref,_ in chosen if split=='pair_stop'}!=set(stopping)-{'cedar'}:
        raise ValueError('Missing control comparison')
    for split in independent:
        if not any(k==split for k,*_ in chosen):
            pick('pivot',lambda *args:True,(split,),priority=score)
    return chosen


def pack(r):
    """Pack a single scene before returning to the parent process."""
    menu=dict(name=r['name'],dataset=r['dataset'],split=r['split'],
              policies=[t['policy'] for t in r['tracks']],prior=r['prior'],film=r['film'],
              outcomes=[dict(state=t['state'],fast=t['fast'],contacts=t['contacts'],
                             brake=t['brake'],audit=dict(stop=t['audit'].get('stop'))) for t in r['tracks']])
    metrics=dict(prior=r['prior'],scene=r['scene'],dataset=r['dataset'],split=r['split'],
                 film=r['film'],probe=r['probe'],tracks=[
                     {k:v for k,v in t.items() if k not in ('frames','wheels','paths','actuator')}
                     for t in r['tracks']])
    return menu,metrics,archive(compact(r).encode())


def render(job):
    return pack(make(job))


def write(out, records, bundle, lock):
    """Emit independently decodable clips and avoid one giant Unicode string."""
    source, license_text, parts = bundle
    player = Path(__file__).with_suffix('.html').read_text()
    manifest,rows,blocks=zip(*records,strict=True)
    for token,value in [('__THREE_LICENSE__',license_text),('__RENDER__',source),
                        ('__MENU__',compact(manifest)),('__BANK__',compact([COMMANDS,PIVOT_COMMANDS]))]:
        if player.count(token)!=1:
            raise ValueError('Replay template changed at '+token)
        player = player.replace(token,value)
    out.mkdir(exist_ok=True,parents=True)
    start,end=player.split('__TRACES__')
    digest=sha256()
    with (out/'D1-Cedar.html').open('wb') as stream:
        def emit(data):
            chunk=data.encode()
            digest.update(chunk)
            stream.write(chunk)
        emit(start)
        for i,blob in enumerate(blocks):
            emit(f'<script type="application/octet-stream" id="clip{i}">')
            emit(blob)
            emit('</script>\n')
        emit(end)
    metrics = dict(lock=lock,dt=DT,physicsDt=PHYSICS,clipMetres=MAX_RANGE,
                   servoOrder=ORDER,limbOrder=LINKS,sensorOrder=CHANNELS,forecastDt=PLAN_TICKS*DT,
                   horizon=HORIZON,meshes=parts,vendorMounts=22,correctionOrder=COMMANDS,previousOrder=PIVOT_COMMANDS,
                   vendorSha256={k:v[1] for k,v in MESHES.items()},cameraSha256=DIGESTS,
                   htmlSha256=digest.hexdigest(),rows=rows)
    (out/'D1-Cedar-metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    print('verified',len(records),'film',sum(r['film'] for r in rows),flush=True)


def main(out):
    from .cedar_eval import digest,read
    from .pivot_eval import read as prior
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
            if r['scene']!=old[name]['scene'] or r['runs']['pivot']!=old[name]['runs']['pivot']:
                raise ValueError('Historical scene or Pivot result changed')
            r['prior'] = dict(cases[name],diagnosis=impacts[name])
    selected = choose(rows)
    if {g['scene']['name'] for _,g,_,_ in selected if g.get('prior')}!=set(cases):
        raise ValueError('Missing historical replay')
    # Open on a Pivot comparison even when there is no intervention win.
    first = next(i for i,(key,r,ref,film) in enumerate(selected)
                 if key in ('test','stress') and ref=='pivot')
    selected.insert(0,selected.pop(first))
    selected[1:1] = paired_choices()
    # Limit the film to 18 clips. All other comparisons are still in the
    # interactive player, including every failure from the preceding round.
    if sum(item[-1] for item in selected)>18:
        for i in range(len(selected)-1,-1,-1):
            split,row,ref,film=selected[i]
            if film and split=='probe':
                selected[i]=(split,row,ref,False)
                if sum(item[-1] for item in selected)==18:break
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
    with ProcessPoolExecutor(2) as pool:
        for r in pool.map(render,[(bundle[2],item) for item in selected]):
            records.append(r)
            print('pair',len(records),len(selected),r[0]['name'],flush=True)
    if lock!=digest():
        raise ValueError('Sealed evaluation inputs changed during replay')
    write(out,records,bundle,lock)


if __name__=='__main__':
    if sys.argv[1]=='before':
        before()
    else:
        main(Path(sys.argv[1]))
