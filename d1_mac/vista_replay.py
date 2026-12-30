"""Vista paired OEM replay. Keep terminal time and exact actuator data for each arm."""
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
from .cedar_replay_motor import ServoLog,ORDER
from .cedar_replay import Signals as PreviousCedar,PreviousSignals,COMMANDS,PIVOT_COMMANDS,pack
from .vista_eval import read,digest,simulate as official
from .span_review import missed


def simulate(scene,mode,capture):
    if mode!='phase_mean':return official(scene,mode,capture)
    from .vista_feedback import phase,digest as feedback_digest
    assert feedback_digest()==read('feedback_lock')
    means=read('means')['phase_mean']
    def record(s,a,first):
        if first:
            original=a.accept
            def switch(x,y):
                if not a.reason:y[:12]=means[phase(a)]
                original(x,y)
            a.collect=switch
        capture(s,a,first)
    return official(scene,'vista',record)


class Signals(PreviousCedar):
    def sample(self,frame,actor):
        super().sample(frame,actor)
        if not hasattr(actor,'features'):return
        x=actor.features
        frame['space']=None if x is None else [x[12],x[13],x[14],x[18],x[19],x[15],x[16]]
        if actor.choices and actor.choices[-1][0]==actor.tick:
            frame['jumpQ']=actor.choices[-1][2] if actor.choices[-1][1]=='jump' else None

    def finish(self,frames,saved,policy):
        return super().finish(frames,saved,'cedar' if policy=='vista' else policy)


def make(job):
    parts, (split, record, ref, film) = job
    scene, tracks, env = record['scene'], [], None
    probe = None
    for policy in (ref,'vista'):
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

        outcome=simulate(scene,policy,capture)
        saved=record['runs'][policy]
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
        if split in ('test','stress') and policy in ('vista','no_timing'):
            report['flight']=motor.flight(saved['actions'])
            if report['flight']!=recorded['flight']:raise ValueError('Physical takeoff times changed')
        if split in ('test','stress') and policy=='vista':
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
    moving = np.ptp([f['railX'] for f in left+right], axis=0).max() > 0.
    return dict(scene=scene, name=scene['name'], base=env, tracks=tracks, moving=bool(moving),
                split=split, film=film, probe=probe, prior=record.get('prior'),
                dataset={'test':'独立测试', 'stress':'加压测试',
                     'feedback':'补充双障诊断','pair_stop':'连续越障制动专项', 'archive':'Cedar 历史复核', 'dev':'开发集','probe':'同状态动作对照'}[split])



def render(job):
    return pack(make(job))


def template():
    text=Path(__file__).with_name('cedar_replay.html').read_text()
    text=text.replace('Cedar','Vista').replace("cedar:'Vista · 本轮策略'", "cedar:'Cedar · 上轮策略',vista:'Vista · 本轮策略'")
    text=text.replace('const names={',"const names={phase_mean:'按阶段取平均动作',no_motor:'关闭轮腿增量',warm:'循环网络训练前',no_cadence:'去节奏控制',")
    text=text.replace('<option value="probe">同状态动作对照','<option value="feedback">补充双障')
    text=text.replace('历史全部失败','上轮 29 例').replace('Vista  逐拍轮腿控制','Vista  横向感知与制动')
    text=text.replace("    badge(330,178,340,'深度","""    if(a.space){
      const [w,y,c,gap]=a.space;
      const hint=a.jumpQ!=null?(a.jumpQ>0?'提前起跳':'继续观察'):'宽 '+(c?'≥':'')+fixed(w)+' m';
      badge(330,178,340,hint+'     预计刹停余量 '+fixed(gap)+' m',accent);
    }else badge(330,178,340,'深度""")
    return text


def write(out, records, bundle, lock):
    """Emit independently decodable clips and avoid one giant Unicode string."""
    source, license_text, parts = bundle
    player = template()
    manifest,rows,blocks=zip(*records,strict=True)
    for token,value in [('__THREE_LICENSE__',license_text),('__RENDER__',source),
                        ('__MENU__',compact(manifest)),('__BANK__',compact([COMMANDS,PIVOT_COMMANDS]))]:
        if player.count(token)!=1:
            raise ValueError('Replay template changed at '+token)
        player = player.replace(token,value)
    out.mkdir(exist_ok=True,parents=True)
    start,end=player.split('__TRACES__')
    digest=sha256()
    with (out/'D1-Vista.html').open('wb') as stream:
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
    (out/'D1-Vista-metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    print('verified',len(records),'film',sum(r['film'] for r in rows),flush=True)


def choose():
    selected=[]
    def add(split,r,base,film):
        selected.append((split,r,base,film))
    test,stress,pair,old=[read(k)['rows'] for k in ('test','stress','pair_stop','archive')]
    study=[('stress',r) for r in stress]+[('test',r) for r in test]
    # Include successes AND regressions. This is an illustration, never the denominator.
    pick=set()
    for mode in ('pivot','rule','direct','cedar','no_timing','no_motor','warm','no_cadence'):
        for a,b in [(True,True),(True,False),(False,True),(False,False)]:
            for split,row in study:
                v,m=row['runs']['vista'],row['runs'][mode]
                if v['fast']!=a or m['fast']!=b:continue
                if row['scene']['name'] in pick or (a and b and len(v['actions'])<2):continue
                if mode=='no_timing' and v['actions']==m['actions']:continue
                pick.add(row['scene']['name'])
                add(split,row,mode,(mode=='pivot' and a and b) or (mode in ('rule','direct','cedar') and a!=b))
                break
    supplemental=read('feedback')['rows']
    for win in (True,False):
        sample=next(r for r in supplemental if r['runs']['vista']['fast']==win and r['runs']['phase_mean']['fast']!=win)
        add('feedback',sample,'phase_mean',True)
    from .span_stop import stopped
    for ok in (True,False):
        sample=next((r for r in pair if stopped(r,'vista',True)==ok),None)
        if sample:add('pair_stop',sample,'cedar',True)
    groups=set()
    for row in old:
        a,b=row['runs']['cedar'],row['runs']['vista']
        if not (missed(a) or a['reason']=='forecast'):continue
        group=(a['reason']=='forecast',b['fast'])
        add('archive',row,'cedar',group not in groups)
        groups.add(group)
    assert sum(k=='archive' for k,_,_,_ in selected)==29
    return selected


def main(out):
    lock=read('lock')
    assert lock==digest()
    bundle=assets()
    selected=choose()
    records=[]
    with ProcessPoolExecutor(3) as pool:
        for r in pool.map(render,[(bundle[2],item) for item in selected]):
            records.append(r)
            print('pair',len(records),len(selected),r[0]['name'],flush=True)
    assert lock==digest()
    write(out,records,bundle,lock)


if __name__=='__main__':main(Path(sys.argv[1]))
