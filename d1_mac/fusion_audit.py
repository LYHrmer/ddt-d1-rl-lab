"""Observer-only evaluation of paired D1 fusion circuits, from rest."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from .d435_run import digest
from .drive_server import Session,WEIGHTS
from .fusion_policy import FILE,INITIAL,KEYS
from .fusion_world import GOAL,HOLDOUT,HORIZON
from .split_audit import SupportAudit,vertical_force
from .step_env import DT
from .vector_policy import FILE as VECTOR


# Only the explicit manual-oracle comparator receives a route marker.
HANDOFF_X = 13.65
ARMS = ('learned','previous','initial','manual','blind')


class _Trace(SupportAudit):
    """Use the published stair protocol, plus 20 ms wheel loads for replay."""
    def __init__(self,s,loads):
        super().__init__(s.p,s.world.edges,10**8)
        self.count = s.p.tick*10
        self.sensor_record = s.sensors.record
        self.loads = loads
        self.front = self.rear = 0.

    def record(self,p,action):
        self.sensor_record(p,action)
        super().record(p,action)
        if self.loads:
            for i,c in enumerate(p.d.contact):
                if c.efc_address<0:
                    continue
                wheel = c.geom1 if c.geom1 in self.wheels else c.geom2
                if wheel not in self.wheels:
                    continue
                mj.mj_contactForce(p.m,p.d,i,self.force)
                load = max(0.,vertical_force(c,self.force,wheel))/10.
                if self.wheels[wheel]<2:
                    self.front += load
                else:
                    self.rear += load

    def sample(self,hit):
        crossed = [s for s in self.stairs if None not in s.cross_ms]
        active = sum(min(s.peak_command_air)>=20 for s in crossed)
        packet = dict(front_n=self.front,rear_n=self.rear,crossed=len(crossed),active=active,hit=hit)
        self.front = self.rear = 0.
        return packet


def _speed(trace,left,right):
    """Mean ground vx between the first left and right forward crossings."""
    times = []
    for edge in (left,right):
        ids = np.flatnonzero(trace[:,1]>=edge)
        if not len(ids) or ids[0]==0:
            return None
        i = ids[0]
        x0,x1 = trace[i-1:i+1,1]
        times.append(trace[i-1,0]+DT*(edge-x0)/(x1-x0))
    return float((right-left)/(times[1]-times[0]))


def run(seed=0,previous=False,callback=None,*,blind=False,initial=False,manual=False,world=None,baseline=False,
        balance=False,balance_weights=None):
    if sum((previous,blind,initial,manual))>1:
        raise ValueError('Select just one comparator')
    s = Session('fusion',layout=seed,previous=previous or manual,blind=blind,
                fusion_weights=INITIAL if initial else None,world=world,balance=balance,balance_weights=balance_weights,
                baseline=baseline or previous or initial or blind or manual)
    handoff = None
    goal = s.goal
    horizon = max(HORIZON,goal*2.6)
    p = s.p
    observer = _Trace(s,callback is not None)
    s.sensors.record = observer.record
    m,d = p.m,p.d
    boxes = s.world.boxes
    obstacles = [m.geom(f'barrier_{i}').id for i in range(len(boxes))]
    moving = [i for i in range(m.ngeom) if m.geom_bodyid[i] and m.geom_contype[i]]
    gaps = [math.inf]*len(boxes)
    samples = [(0.,*d.qpos[:2],d.qvel[0],0.)]
    stages = {}
    first = at_detection = None
    hit = False
    if callback:
        callback(s,dict(vx=0.,vy=0.,yaw_rate=0.,detected=False,stage='idle'),observer.sample(False))
    for tick in range(round(horizon/DT)):
        now = tick*DT
        # In the manual reference only, a human with the course map switches
        # from the original slalom to the original stair driver at the ramp exit.
        if manual and s.obstacle is not None and p.d.qpos[0]>=HANDOFF_X:
            s.obstacle = None
            handoff = now
        s.command(dict(speed=.60 if manual else 2.2),now)
        s.step(now)
        cmd = (dict(s.obstacle.last) if s.obstacle is not None else
               dict(vx=.60,vy=0.,yaw_rate=0.,stage='terrain',detected=False))
        cmd.setdefault('stage','avoid' if cmd['detected'] else 'cruise')
        stages[cmd['stage']] = stages.get(cmd['stage'],0)+1
        if cmd['detected'] and first is None:
            first = now
            at_detection = float(samples[-1][3])
        # Include the final mj_forward packet. An impact on the last 2 ms
        # substep can otherwise coincide with a non-wheel fall termination.
        hit |= bool(s.sensors.collision or any(
            g in s.sensors.barriers for g in d.contact.geom.reshape(-1)))
        x,y = map(float,d.qpos[:2])
        yaw = math.atan2(d.xmat[p.b,3],d.xmat[p.b,0])
        samples.append(((tick+1)*DT,x,y,float(d.qvel[0]),yaw))
        for j,b in enumerate(boxes):
            if abs(x-b['x'])<1.2:
                gap = min(mj.mj_geomDistance(m,d,i,obstacles[j],2.,None) for i in moving)
                gaps[j] = min(gaps[j],float(gap))
        if callback:
            callback(s,cmd,observer.sample(hit))
        if s.terminal or x>=goal or hit:
            break
    terminal = 'collision' if hit else s.terminal or ('finish' if x>=goal else 'timeout')
    arrived = bool(x>=goal and terminal=='finish' and not hit)
    metrics = observer.metrics(p,not arrived)
    crossed = sum(r['crossed'] for r in observer.detail)
    active = sum(r['crossed']*r['active'] for r in observer.detail)
    passed = bool(arrived and metrics['clean'] and metrics['steps_passed']==4)
    trace = np.array(samples)
    motions = 0
    for i in range(10,len(samples),10):
        _,x0,y0,_,a = samples[i-10]
        _,x1,y1,_,b = samples[i]
        turn = math.remainder(b-a,math.tau)
        c,u = math.cos(a+.5*turn),math.sin(a+.5*turn)
        dx,dy = x1-x0,y1-y0
        if c*dx+u*dy>.1*.2 and abs(c*dy-u*dx)>.04*.2 and abs(turn)>.08*.2:
            motions += 1
    return dict(seed=seed,previous=previous,blind=blind,initial=initial,manual=manual,
                handoff_s=handoff,boxes=boxes,profile=s.world.profile,
                hit=hit,terminal=terminal,passed=passed,crossed=crossed,active=active,
                active_pass=passed and active==4,sustained_ms=metrics['sustained_ms'],
                supported_pass=bool(metrics['complete']),clean=bool(metrics['clean']),
                elapsed_s=samples[-1][0],x_m=x,y_m=y,yaw_deg=math.degrees(yaw),
                peak_roll_deg=metrics['max_roll_deg'],peak_pitch_deg=metrics['max_pitch_deg'],
                peak_y_m=float(max(abs(trace[:,2]))),first_seen_s=first,first_seen_vx_mps=at_detection,
                peak_vx_mps=float(trace[:,3].max()),cruise_mps=_speed(trace,2.,3.),
                approach_peak_mps=float(trace[trace[:,1]<=3.,3].max()),
                box_mps=[_speed(trace,b['x']-.25,b['x']+.25) for b in boxes],
                min_gap_mm=[round(v*1000,3) if math.isfinite(v) else None for v in gaps],
                traverse_mps=metrics['traverse_mps'],combined_motion_s=motions*.2,
                stages_s={k:v*DT for k,v in stages.items()},risers=observer.detail)


def _task(task):
    seed,key = task
    return run(seed,previous=key=='previous',blind=key=='blind',
               manual=key=='manual',initial=key=='initial',baseline=True)


def summary(arm):
    def mean(values):
        available = [v for v in values if v is not None]
        return float(np.mean(available)) if available else None
    passed = [r for r in arm if r['passed']]
    gaps = [g for r in passed for g in r['min_gap_mm'] if g is not None]
    return dict(trials=len(arm),passed=len(passed),active_pass=sum(r['active_pass'] for r in arm),
                supported_pass=sum(r['supported_pass'] for r in arm),
                collisions=sum(r['hit'] for r in arm),timeouts=sum(r['terminal']=='timeout' for r in arm),
                falls=sum(r['terminal']=='fallen' for r in arm),min_gap_mm=min(gaps,default=None),
                mean_time_s=mean(r['elapsed_s'] for r in passed),
                mean_cruise_mps=mean(r['cruise_mps'] for r in arm),
                mean_first_seen_vx_mps=mean(r['first_seen_vx_mps'] for r in arm),
                mean_traverse_mps=mean(r['traverse_mps'] for r in arm),
                mean_peak_vx_mps=mean(r['peak_vx_mps'] for r in arm),
                mean_active_steps=mean(r['active'] for r in arm),
                mean_box_mps=[mean(r['box_mps'][i] for r in arm) for i in range(2)],
                measured_box_windows=[sum(r['box_mps'][i] is not None for r in arm) for i in range(2)],
                mean_combined_motion_s=mean(r['combined_motion_s'] for r in passed))


def evaluate(path,jobs):
    start = perf_counter()
    hashes = [digest(f) for f in (FILE,VECTOR,WEIGHTS)]
    rows = {seed:{} for seed in (0,*HOLDOUT)}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [(seed,k) for seed in rows for k in ARMS]
        for (seed,key),r in zip(tasks,pool.map(_task,tasks),strict=True):
            rows[seed][key] = r
            print(seed,key,r['terminal'],round(r['x_m'],2),r['active'],flush=True)
    if hashes!=[digest(f) for f in (FILE,VECTOR,WEIGHTS)]:
        raise ValueError('Policy changed during evaluation')
    demo = rows.pop(0)
    stats = {k:summary([row[k] for row in rows.values()]) for k in ARMS}
    for group in (demo,*rows.values()):
        if any(group[k][name]!=group['learned'][name]
               for name in ('boxes','profile') for k in ARMS):
            raise ValueError('Unmatched physical layouts')
    paired = {}
    for key in ('previous','initial','manual'):
        both = [r for r in rows.values() if r['learned']['passed'] and r[key]['passed']]
        paired[key] = dict(trials=len(both))
        for arm in ('learned',key):
            paired[key][arm] = (sum(r[arm]['elapsed_s'] for r in both)/len(both) if both else None)
    report = dict(policy_sha256=hashes[0],vector_sha256=hashes[1],terrain_sha256=hashes[2],
                  goal_m=GOAL,timeout_s=HORIZON,request_mps=2.2,jobs=jobs,
                  initial_parameters=dict(zip(KEYS,INITIAL,strict=True)),
                  manual_request_mps=.6,manual_switch_m=HANDOFF_X,paired_times_s=paired,
                  elapsed_s=perf_counter()-start,summary=stats,demo=demo,holdout=list(rows.values()))
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return stats


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=4)
    args = p.parse_args()
    print(evaluate(args.path,args.jobs))
