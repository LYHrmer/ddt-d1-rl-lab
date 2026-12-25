"""Risk-sensitive CEM for six low- and two variable-grip cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import numpy as np

from .grip_reserve_steady import ROOT,Steady,LIMIT
from .grip_train import Session,apply_domain,DT,SPEC
from .grip_load_train import road
from .split_audit import SupportAudit

SEED=951742


def archive():
    source=json.loads((ROOT.parent/'grip_joint/evaluation.json').read_text())
    return source['history']+source['held']


def init():
    global cases,cache,hard
    cases=archive()
    cache={}
    hard=[i for i,c in enumerate(cases) if not c['current']['passed']]
    assert len(cases)==997 and len(hard)==8


def checkpoint(c):
    d,cmd=c['domain'],c['command']
    s=Session('stairs_80')
    apply_domain(s.p,d)
    s.grip=Steady(steady_weights=np.zeros_like(LIMIT))
    surf=road(d)
    for i in range(250):
        if i>=d['delay']:s.command(dict(speed=cmd),i*DT)
        if surf:surf(s.p)
        s.step(i*DT)
        if s.p.d.qpos[0]>1.51:break
    if s.grip.steady_count:raise RuntimeError('Early trigger')
    return s,i+1


def rollout(job):
    i,w=job
    c=cases[i]
    d,cmd=c['domain'],c['command']
    if i not in cache:cache[i]=checkpoint(c)
    s,start=deepcopy(cache[i])
    s.grip.steady_w=w
    p=s.p
    profile=s.world.profile
    edges=[(x,z) for (x0,z0),(x,z) in zip(profile,profile[1:]) if x==x0 and z>z0]
    audit=SupportAudit(p,edges,1<<30)
    original=s.sensors.record
    def record(plant,action):
        original(plant,action)
        audit.record(plant,action)
    s.sensors.record=record
    surf=road(d)
    peak=err=0.
    speed=np.full(15,cmd)
    reserve=cmd
    for tick in range(start,start+265):
        s.command(dict(speed=cmd),tick*DT)
        if surf:surf(p)
        s.step(tick*DT)
        peak=max(peak,abs(float(p.pitch())*57.29578))
        v=float(p.d.qvel[0])
        speed[tick%15]=v
        reserve=min(reserve,float(speed.mean()))
        err+=(v-cmd)**2
        x=float(p.d.qpos[0])
        if peak>42 or reserve<-.3 or s.terminal or x>=SPEC['goal']:break
    ok=x>=SPEC['goal'] and peak<40
    impulse=sum(map(sum,audit.upward.values()))
    active=sum(min(t.peak_command_air)>=20 and None not in t.cross_ms for t in audit.stairs)
    score=40*ok+5*x+3*active+5*reserve-.13*peak-.037*impulse-28*np.sqrt(err/(tick-start+1))
    return [int(ok),round(float(score),4),active,round(float(impulse),3)]


def fit(pool,out):
    rng=np.random.default_rng(SEED)
    mean=np.array([0.,-.05,1.,0.,-.04,1.,1.,1.,.3,.3,0.,0.])
    sd=LIMIT*.42
    history=[]
    for epoch in range(8):
        ids=(hard[::2] if epoch%2==0 else hard[1::2]) if epoch<6 else hard
        batch=np.clip(rng.normal(mean,sd,(11,len(mean))),-LIMIT,LIMIT)
        batch[0]=mean
        result=iter(pool.map(rollout,[(i,w) for w in batch for i in ids]))
        rows=[]
        for w in batch:
            trials=[next(result) for i in ids]
            scores=[x[1] for x in trials]
            rows.append(dict(w=w.tolist(),score=float(np.mean(scores)+.4*min(scores)),rollouts=trials))
        rows.sort(key=lambda r:-r['score'])
        elite=np.array([t['w'] for t in rows[:4]])
        mean=.20*mean+.80*elite.mean(0)
        sd=np.maximum(.07*LIMIT,.35*sd+.65*elite.std(0))
        history.append(dict(rows=rows,indices=ids))
        (out/'epochs.json').write_text(json.dumps(history))
        print(epoch,round(rows[0]['score'],2),rows[0]['rollouts'],flush=True)
    return history


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('out',type=Path)
    args.add_argument('--workers',type=int,default=3)
    a=args.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    init()
    with ProcessPoolExecutor(a.workers,initializer=init) as pool:
        fit(pool,a.out)


if __name__=='__main__':
    main()
