"""Mirrored CEM on complete MuJoCo episodes. No 461xx test cases in either stage."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from .traction_policy import save,INIT,STD,HIGH,LOW
from .traction_audit import run
from .mixed_eval import write_csv
from .quad_world import COURSES

HARD=('quad_cross',44112,.60)
SEED=147113


def evaluate(task):
    n,k,v,w=task
    r=run(n,k,v,weights=w)
    for key in ('events','layout','peak_flex','slide_mm'):
        del r[key]
    r['reward']=(950*r['passed']+480*r['stable']+200*min(1.,r['x']/r['goal'])
                 +360*r['early']/max(1,r['targets'])-18*(r['targets']-r['lifted'])
                 -9*r['roll_deg']-3*r['pitch_deg']-9*r['yaw_deg']-450*r['max_y_m']
                 -410*r['speed_rmse']-340*abs(r['mean_mps']-v)-1000*r['smooth']
                 -950*(r['lateral_rms_mps'] or 0)-4200*(r['slip_rms_mps'] or 0))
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
                          anchor=samples[0]['stable'],
                          score=float(.78*reward.mean()+.22*reward.min()),
                          early=sum(r['early'] for r in samples),
                          lifted=sum(r['lifted'] for r in samples),
                          targets=sum(r['targets'] for r in samples),
                          offset=max(r['max_y_m'] for r in samples),
                          max_yaw=max(r['yaw_deg'] for r in samples)))
    return sorted(table,key=lambda r:(r['anchor'],r['passed'],r['stable'],r['score']),reverse=True)


def schedule(i):
    return [HARD,('quad_rocks',45111+i,.52+.04*i),
            ('quad_cross',(43106,44108,45122,45123,45124)[i],(.60,.60,.54,.66,.60)[i]),
            ('quad_split' if i!=3 else 'quad_bank',45131+i,.66 if i%2 else .56)]


def search(out,jobs,*,center,seed,initial,floor,low,batch,extra=()):
    start=perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    mu=center.copy()
    sigma=initial*STD
    rng=np.random.default_rng(seed)
    samples=[]
    options=[mu.copy()]
    train=[]
    val=[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(5):
            noise=rng.normal(size=(5,len(mu)))
            population=np.clip(np.vstack((mu,options[-2] if i else center,mu+sigma*np.vstack((noise,-noise)))),low,HIGH)
            cases=batch(i)
            table=score(pool,cases,population,i,train)
            elite=population[[r['member'] for r in table[:3]]]
            mu=np.clip(.15*mu+.85*elite.mean(0),low,HIGH)
            sigma=np.maximum(floor*STD,.52*sigma+.48*elite.std(0))
            samples.append(population)
            options.extend([elite[0].copy(),mu.copy()])
            for j in (len(options)-2,len(options)-1):
                save(out/f'candidate-{j}.json',options[j])
            write_csv(out/'train.csv',train)
            print(i,table[0],perf_counter()-start,flush=True)
        save(out/'candidate-0.json',center)
        np.savez(out/'search.npz',weights=samples,options=options)
        cases=[HARD,('quad_cross',43106,.60),('quad_split',43103,.60),*extra,
               *[(name,k,v) for name in COURSES for k,v in ((0,.60),(45241,.52),(45242,.68),(45243,.60))]]
        table=score(pool,cases,options,5,val)
        write_csv(out/'validation.csv',val)
    save(out/'policy.json',options[table[0]['member']])
    report=dict(seed=seed,train=len(train),selection=len(val),jobs=jobs,chosen=table[0],
                candidates=table,elapsed_s=perf_counter()-start)
    (out/'fit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('selected',table[0],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    low=LOW.copy()
    low[2]=.008  # Stage 1 tried longer previews only.
    search(args.out,args.jobs,center=INIT,seed=SEED,initial=1.,floor=.23,low=low,batch=schedule)
