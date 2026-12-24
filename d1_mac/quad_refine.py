"""Stage two. Reward lifting ahead of the nominal tyre envelope on asymmetric terrain."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from .quad_policy import load,save,STD,HIGH,LOW
from .quad_audit import run
from .mixed_eval import write_csv
from .quad_world import COURSES

HARD=(('quad_cross',43106,.60),('quad_split',43103,.60))
SEED=864271


def evaluate(task):
    n,k,v,w=task
    r=run(n,k,v,weights=w)
    events=r.pop('events')
    r.pop('layout')
    r.pop('peak_flex')
    r['early']=sum(e['early'] for e in events)
    r['slide']=max(r.pop('slide_mm'),default=0.)
    r['reward']=(900*r['passed']+520*r['stable']+180*min(1.,r['x']/r['goal'])
                 +240*r['early']/max(1,len(events))-10*(len(events)-r['lifted'])
                 -13*r['roll_deg']-4.5*r['pitch_deg']-5*r['yaw_deg']-510*r['max_y_m']
                 -270*r['speed_rmse']-260*abs(r['mean_mps']-v)-1300*r['smooth']
                 -.12*min(200.,r['slide']))
    return r


def score(pool,cases,options,i,history):
    tasks=[(n,k,v,w) for n,k,v in cases for w in options]
    rows=list(pool.map(evaluate,tasks))
    for j,r in enumerate(rows):
        history.append(dict(generation=i,member=j%len(options),**r))
    table=[]
    for j in range(len(options)):
        samples=rows[j::len(options)]
        reward=np.array([r['reward'] for r in samples])
        table.append(dict(member=j,passed=sum(r['passed'] for r in samples),
                          stable=sum(r['stable'] for r in samples),
                          anchors=sum(r['stable'] for r in samples[:2]),
                          score=float(.8*reward.mean()+.2*reward.min()),
                          early=sum(r['early'] for r in samples),
                          lifted=sum(r['lifted'] for r in samples),
                          targets=sum(r['targets'] for r in samples),
                          offset=max(r['max_y_m'] for r in samples),
                          max_roll=max(r['roll_deg'] for r in samples)))
    return sorted(table,key=lambda r:(r['passed'],r['stable'],r['anchors'],r['score']),reverse=True)


def refine(source,out,jobs):
    start=perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    first=load(source)
    mu=first.copy()
    mu[:2]=.16,.16
    sigma=STD*.55
    sigma[:2]=.022
    mu[8]=.074
    rng=np.random.default_rng(SEED)
    samples=[]
    options=[first]
    train=[]
    val=[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(4):
            noise=rng.normal(size=(5,len(mu)))
            population=np.clip(np.vstack((mu,options[-1],mu+sigma*np.vstack((noise,-noise)))),LOW,HIGH)
            cases=[*HARD,('quad_rocks',43411+i,.52+.04*i),
                   ('quad_cross' if i%2 else 'quad_split',43421+i,.66 if i%2 else .56)]
            table=score(pool,cases,population,i,train)
            elite=population[[r['member'] for r in table[:3]]]
            mu=.15*mu+.85*elite.mean(0)
            sigma=np.maximum(.18*STD,.52*sigma+.48*elite.std(0))
            samples.append(population)
            options.extend([elite[0].copy(),mu.copy()])
            write_csv(out/'hard.csv',train)
            print(i,table[0],perf_counter()-start,flush=True)
        np.savez(out/'hard.npz',weights=samples,options=options)
        cases=[*HARD,*[(name,k,v) for name in COURSES for k,v in ((0,.60),(43541,.52),(43542,.68))]]
        table=score(pool,cases,options,4,val)
        write_csv(out/'hard_validation.csv',val)
    save(out/'policy.json',options[table[0]['member']])
    report=dict(seed=SEED,train=len(train),selection=len(val),jobs=jobs,chosen=table[0],
                candidates=table,elapsed_s=perf_counter()-start)
    (out/'hard.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('selected',table[0],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    refine(args.source,args.out,args.jobs)
