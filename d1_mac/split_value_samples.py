"""Collect paired, post-action MuJoCo outcomes from a single, complete live state."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import argparse
import json
import numpy as np
from .drive_server import DT,Session
from .grip_train import SPEC
from .grip_load_train import road
from .p0_meter import apply_domain
from .train_coord import ramp
from .reserve_cases import fresh
from .effect_cases import ROOT as ARCHIVE,KEYS
from .grip_split_value import Intervention,FEATURES,PERIOD,POSE,DRIVE
from .select_phase import save

HORIZON=20
SEEDS=dict(extra=257156,validation=810432,blind=8327190,confirmation=2914836)
ARMS=((0,0),(1,0),(0,1),(1,1))


def scenarios(split):
    if split=='archive':
        for group in ('focus','blind'):
            for r in json.loads((ARCHIVE/(group+'.json')).read_text())['rows']:
                yield dict({k:r[k] for k in KEYS},name=r['name'])
    else:
        n={'extra':64,'validation':32,'blind':96,'confirmation':96}[split]
        for c in fresh(SEEDS[split],n=n):
            yield dict(c,name=f"{split}-{c['group']}-{c['index']}")


def advance(s,c,i,surface):
    delay=c['domain']['delay']
    cmd=ramp(c,(i-delay)*DT) if i>=delay else 0.
    if i>=delay:s.command(dict(speed=cmd),i*DT)
    if surface:surface(s.p)
    s.step(i*DT)
    return cmd


def branch(source,c,i,surface,arm,observe=None):
    s=deepcopy(source)
    finish=observe(s) if observe is not None else None
    s.grip.branch=arm
    p=s.p
    trace=[]
    start=float(p.d.qpos[0])
    for j in range(i,i+HORIZON):
        target=advance(s,c,j,surface)
        if j==i:
            if s.grip.first is None:return None
            first=s.grip.applied_phase.copy()
        trace.append((p.pitch(),float(p.d.qvel[4]),float(p.d.qvel[0]),target))
        if s.terminal or p.d.qpos[0]>=SPEC['goal']:break
    pitch,rate,v,cmd=np.array(trace).T
    dx=float(p.d.qpos[0])-start
    # Both objectives see the same duration and only post-branch states.
    failed=bool(s.terminal and s.terminal!='finish')
    m=dict(ticks=len(trace),failed=failed,peak=float(abs(pitch).max()),
           tilt=float(np.sqrt(np.mean(pitch**2))),rate=float(np.sqrt(np.mean(rate**2))),
           rmse=float(np.sqrt(np.mean((cmd-v)**2))),reverse=float(np.maximum(-v,0.).sum()*DT),
           distance=dx,debt=float(cmd.sum()*DT-dx))
    if finish is not None:m.update(finish())
    return s.grip.first,first,m


def collect(c):
    s=Session('stairs_80')
    apply_domain(s.p,c['domain'])
    s.grip=Intervention()
    surface=road(c['domain'])
    rows=[]
    states=[]
    # Pre-declared schedule. No reference to future active duration or outcomes.
    for i in range(SPEC['ticks']):
        age=s.grip.settle_age
        if age>0 and (age-1)%PERIOD==0 and i+HORIZON<=SPEC['ticks']:
            arms=[]
            for arm in ARMS:
                trial=branch(s,c,i,surface,arm)
                if trial is None:
                    if arms:raise ValueError('Unmatched decision')
                    break
                arms.append(trial)
            if arms:
                obs=arms[0][0]
                if not all(r[0]==obs for r in arms) or len(obs)!=len(FEATURES):raise ValueError('Fork drift')
                a,b,d,e=[r[1] for r in arms]
                if not (np.array_equal(a[DRIVE],b[DRIVE]) and np.array_equal(a[POSE],d[POSE])
                        and np.array_equal(e[POSE],b[POSE]) and np.array_equal(e[DRIVE],d[DRIVE])):
                    raise ValueError('First action changed the other channel')
                if all(r[2]['ticks']==HORIZON or r[2]['failed'] for r in arms):
                    rows.append(dict(tick=i,obs=obs,arms=[r[2] for r in arms]))
            else:arms=None
        else:arms=None
        advance(s,c,i,surface)
        if arms and (s.grip.decision!=obs or not np.array_equal(s.grip.applied_phase,a)):
            raise ValueError('Copied and live policies disagree')
        states.append(float(s.p.d.qpos[0]))
        if s.terminal or states[-1]>=SPEC['goal'] or (i>=125 and states[-1]-states[-126]<.04):break
    return dict(case=c,rows=rows)


def batch(work,split,jobs,workers):
    rows=[]
    work.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for trial in pool.map(collect,jobs):
            rows.append(trial)
            if len(rows)%32==0:print(split,len(rows),sum(len(t['rows']) for t in rows),flush=True)
    save(work/(split+'.json'),rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('splits',nargs='+',choices=['archive',*SEEDS])
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    for split in a.splits:batch(a.work,split,list(scenarios(split)),a.workers)
