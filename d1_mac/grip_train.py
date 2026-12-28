"""Reproducible low-grip residual policy search on the native D1 stair course."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time

import numpy as np

from .drive_server import DT, Session
from .grip_policy import FIELDS, LIMIT, ROOT, Grip
from .p0_meter import LiveMeter, apply_domain
from .support_terrain import scenarios
from .traction_policy import observe

SPEC = next(s for s in scenarios() if s['name']=='stairs_80')
# Freeze the previous P0 stress cases, which now become explicit training cases.
HARD = [dict(mass=.86,inertia=.84,damping=.82,mu=.51,delay=2),
        dict(mass=1.16,inertia=1.19,damping=1.18,mu=.38,delay=4)]


def samples(rng,n):
    for _ in range(n):
        mass = rng.uniform(.84,1.18)
        yield dict(mu=rng.uniform(.36,.58),mass=mass,inertia=mass*rng.uniform(.95,1.05),
                   damping=rng.uniform(.80,1.20),delay=int(rng.integers(0,6)))


def run(job,trace=None,*,controller=Grip,road=None,index=None,audit=False,timeline=False,
        schedule=None,stage_detail=False,tracking_detail=False,force_audit=None,stair_policy=None):
    domain,cmd,w,train = job
    if stage_detail and not audit:
        raise ValueError('Stage contact detail requires audit=True')
    if force_audit is not None and not audit:
        raise ValueError('Force recorder requires audit=True')
    # Drive the actuator command at 50 Hz, never expose the schedule to the policy.
    setpoint = 0.
    targets = []
    s = Session('stairs_80',stair_policy=stair_policy) if stair_policy else Session('stairs_80')
    p = s.p
    apply_domain(p,domain)
    s.grip = controller(w) if w is not None else None
    if not train:
        s.sensors.energy = LiveMeter(p)
    frames = []

    def capture():
        if trace is not None:
            f = s.snapshot()
            if schedule is not None:
                f['setpoint'] = setpoint
                f['forwardSpeed'] = float(p.d.qvel[0])
            f['energy'] = s.sensors.energy.snapshot()
            f['force'] = observe(p)[0]
            if hasattr(s.grip,'risk'):
                f.update(risk=s.grip.risk,confidence=s.grip.confidence)
            if hasattr(s.grip,'support'):
                f.update(support=list(s.grip.support),boost=float(s.grip.boost))
            if audit:
                f.update(upwardNs=sum(map(sum,monitor.upward.values())))
                if timeline:
                    # Observe completed crossings at the physics step. The
                    # renderer reads these states only after the trial ends.
                    f['frontNs'] = sum(sum(u[:2]) for u in monitor.upward.values())
                    f['stepNs'] = [sum(monitor.upward[t]) for t in monitor.stairs]
                    f['stepStates'] = [0 if None in t.cross_ms else
                                       2 if min(t.peak_command_air)>=20 else 1
                                       for t in monitor.stairs]
                    f['crossings'] = sum(c is not None for t in monitor.stairs for c in t.cross_ms)
                    if hasattr(s.grip,'count'):
                        f['switchCount'] = int(s.grip.count)
            if hasattr(s.grip,'uncertainty'):
                f.update(uncertainty=float(s.grip.uncertainty),adaptiveGain=float(s.grip.adaptive_gain))
            if index is not None:
                f.update(active=s.grip.active)
            frames.append(f)
    profile = s.world.profile
    edges = [(x,z) for (x0,z0),(x,z) in zip(profile,profile[1:]) if x0==x and z>z0]
    if audit:
        from .split_audit import SupportAudit
        monitor = SupportAudit(p, edges, 1<<30)
        record = s.sensors.record
        def tracked(plant, action):
            record(plant, action)
            if plant.d.qpos[0] > edges[0][0]-.70:
                monitor.record(plant, action)
            if force_audit is not None:
                force_audit(plant,edges)
        s.sensors.record = tracked
    capture()
    edge_x = np.array([x for x,z in edges])[:,None]
    previous = p.d.geom_xpos[p.w,0].copy()
    seen = np.zeros((4,4),bool)
    history = []
    log_decision = getattr(force_audit,'decision',None)
    risks = []
    state = 'timeout'
    for i in range(SPEC['ticks']):
        elapsed = i-domain.get('delay',0)
        if elapsed>=0:
            setpoint = cmd if schedule is None else schedule(elapsed*DT)
            s.command(dict(speed=setpoint),i*DT)
        if schedule is not None:
            targets.append(setpoint)
        if road is not None:
            road(p)
        if log_decision:
            # Audit labels are separate from the controller and aligned to
            # the state at input, before any command or physics advance.
            from .traction_policy import observe
            reference = observe(p)[0]
        s.step(i*DT)
        if log_decision:
            log_decision(reference,list(s.sense.loads),s.sense.mode)
        if not train and hasattr(s.grip,'risk'):
            risks.append(s.grip.risk)
        capture()
        x,y = p.d.qpos[:2]
        history.append([x,p.d.qvel[0],math.degrees(p.pitch())])
        wheels = p.d.geom_xpos[p.w]
        now = wheels[:,0]
        seen |= (previous<edge_x) & (edge_x<=now)
        previous = now.copy()
        if s.terminal and s.terminal!='finish':
            state = s.terminal
        elif x < -2.4 or abs(y)>s.width/2-.32:
            state = 'boundary'
        elif x>=SPEC['goal']:
            state = 'finish'
        elif s.terminal:
            state = 'early_finish'
        elif i>=125 and x-history[-126][0]<.04:
            state = 'stall'
        elif train and (p.d.qvel[0]<-.30 or abs(history[-1][2])>28):
            state = 'train_abort'
        else:
            continue
        break
    x,v,pitch = np.array(history).T
    margin = (wheels[:,0]-p.m.geom_size[p.w,0]).min()-edges[-1][0]
    elev = wheels[:,2].min()-edges[-1][1]
    passed = bool(state=='finish' and seen.all() and margin>=0 and elev>0)
    region = (x>=edges[0][0]-.5) & (x<=edges[-1][0]+.5)
    requested = cmd if schedule is None else np.asarray(targets)[region]
    rmse = float(np.sqrt(np.mean((v[region]-requested)**2))) if region.any() else 1.
    peak = float(abs(pitch).max())
    extra = {}
    if tracking_detail:
        error=np.abs(v[region]-requested)
        extra['p95_mps']=float(np.quantile(error,.95)) if len(error) else None
        extra['peak_error_mps']=float(error.max()) if len(error) else None
    if audit:
        extra['upward_Ns'] = float(sum(map(sum,monitor.upward.values())))
        extra['front_Ns'] = float(sum(sum(u[:2]) for u in monitor.upward.values()))
        stages = [bool(min(t.peak_command_air)>=20 and None not in t.cross_ms) for t in monitor.stairs]
        extra['active_steps'] = sum(stages)
        if stage_detail:
            extra['stages'] = [
                dict(active=active, upward_Ns=float(sum(monitor.upward[t])))
                for active,t in zip(stages,monitor.stairs,strict=True)]
    if train:
        # Terminal success, worst-case posture and maintaining momentum under slip.
        if not region.any():
            return -30.
        return (float(passed)*15 + float(x[-1])*2 - peak*.12 - rmse*4
                - abs(float(v[region].mean())-float(np.mean(requested)))*9 + min(.22,float(v[region].min()))*2
                + (.23*extra['active_steps']-.02*extra['upward_Ns'] if audit else 0.))
    if trace is not None:
        meta = dict(index=index,command=cmd) if index is not None else {}
        if timeline:
            frames[-1]['status'] = state
        if audit:
            meta['stages'] = stages
        trace.write(json.dumps(dict(**meta,domain=domain,success=passed,frames=frames),separators=(',',':'))+'\n')
    energy = s.sensors.energy.snapshot()
    return dict(**extra,passed=passed,state=state,end_x_m=float(x[-1]),seconds=len(x)*DT,wheel_edge_crossings=int(seen.sum()),
                peak_pitch_deg=peak,rear_margin_m=float(margin),wheel_center_above_top_m=float(elev),
                speed_rmse_mps=rmse,slip=float(s.grip.peak) if s.grip and not risks else None,
                active_ticks=s.grip.active if s.grip else 0,
                **(dict(peak_risk=float(max(risks)),launch_risk=float(max(risks[:24]))) if risks else {}),
                **{k:energy[k] for k in ('batteryJ','peakW','peak100W')})


def train(pool,out):
    rng = np.random.default_rng(84601)
    start = time.monotonic()
    mean = np.zeros(len(FIELDS))
    std = LIMIT*.28
    elite = []
    log = []
    for g in range(10):
        pop = elite + [mean] + list(rng.normal(mean,std,(15-len(elite),len(mean))).clip(-LIMIT,LIMIT))
        cases = [(d,.6) for d in HARD] + [(d,rng.uniform(.56,.66)) for d in samples(rng,2)]
        jobs = [(d,cmd,w,True) for w in pop for d,cmd in cases]
        reward = np.array(list(pool.map(run,jobs))).reshape(len(pop),-1)
        score = .55*reward.mean(1)+.45*reward.min(1)
        idx = np.argsort(-score)
        elite = [pop[i] for i in idx[:3]]
        chosen = np.array([pop[i] for i in idx[:5]])
        mean = .25*mean+.75*chosen.mean(0)
        std = np.maximum(LIMIT*.035,.4*std+.6*chosen.std(0))
        log.append(dict(cases=cases,best=float(score.max()),control=elite[0].tolist(),
                        success=int((reward>10).sum()),episodes=len(jobs)))
        print(g,log[-1]['success'],round(score.max(),3),np.round(elite[0],4),flush=True)
    finalists = np.unique([r['control'] for r in log],axis=0)
    cases = [(d,.6) for d in HARD] + [(d,rng.uniform(.56,.66)) for d in samples(rng,28)]
    jobs = [(d,cmd,w,True) for w in finalists for d,cmd in cases]
    reward = np.array(list(pool.map(run,jobs))).reshape(len(finalists),-1)
    score = .55*reward.mean(1)+.45*reward.min(1)
    best = finalists[np.argmax(score)]
    print(score,best,flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/'policy.json').write_text(json.dumps(dict(fields=FIELDS,control=best.tolist()),indent=2)+'\n')
    info = dict(seed=84601,elapsed_s=time.monotonic()-start,history=log,
                selection=dict(cases=cases,control=finalists.tolist(),reward=reward.tolist()))
    (out/'training.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        train(pool,args.out)
