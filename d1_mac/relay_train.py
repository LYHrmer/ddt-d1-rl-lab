"""Mirrored cross-entropy search, paired terrain seeds and axial contact feedback."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from .mixed_eval import write_csv
from .relay_policy import INIT, BASE, LOW, HIGH, STD, save
from .relay_audit import run
from .quad_world import COURSES

SEED=7243202
CROSS='quad_cross'
SPLIT='quad_split'
HARD=[(CROSS,43202,.68),(CROSS,43202,.52),(SPLIT,43202,.52),(CROSS,44112,.60)]


def evaluate(task):
    n,k,v,w=task
    r=run(n,k,v,weights=w)
    events=r.pop('events')
    r['rear_early']=sum(e['early'] and e['leg']>=2 for e in events)
    for key in ('layout','peak_flex','slide_mm'):
        del r[key]
    r['reward']=(1150*r['passed']+400*r['stable']+150*min(1.,r['x']/r['goal'])
                 +(460*r['early']+150*r['rear_early'])/max(1,r['targets'])
                 -25*(r['targets']-r['lifted'])-7*r['roll_deg']-6*r['pitch_deg']
                 -8*r['yaw_deg']-370*r['max_y_m']-330*r['speed_rmse']
                 -740*abs(r['mean_mps']-v)-1300*r['smooth']
                 -490*(r['lateral_rms_mps'] or 0)-3000*(r['slip_rms_mps'] or 0))
    return r


def score(pool,cases,pop,i,log):
    rows=list(pool.map(evaluate,[(n,k,v,w) for n,k,v in cases for w in pop]))
    for j,r in enumerate(rows):
        log.append(dict(generation=i,member=j%len(pop),**r))
    out=[]
    for j in range(len(pop)):
        rr=rows[j::len(pop)]
        reward=np.array([r['reward'] for r in rr])
        out.append(dict(member=j,anchors=sum(r['stable'] for r in rr[:len(HARD)]),
                        score=float(.8*reward.mean()+.2*reward.min()),
                        **{key:sum(r[key] for r in rr) for key in ('passed','stable','targets','early','lifted','rear_early')}))
    return sorted(out,key=lambda r:(r['anchors'],r['passed'],r['stable'],r['score']),reverse=True)


def train(out,jobs):
    start=perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    mu,sigma=INIT.copy(),STD.copy()
    rng=np.random.default_rng(SEED)
    candidates=[INIT.copy()]
    train_rows,validation,history=[],[],[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(5):
            z=rng.normal(size=(5,len(mu)))
            pop=np.clip(np.vstack((mu,candidates[-2] if i else BASE,mu+sigma*np.vstack((z,-z)))),LOW,HIGH)
            cases=[*HARD,(SPLIT,[44111,46103,44112,44111,46106][i],.6),
                   (CROSS if i%2 else 'quad_rocks',[44108,46109,43203,44104,47111][i],[.6,.6,.68,.6,.54][i])]
            table=score(pool,cases,pop,i,train_rows)
            elite=pop[[r['member'] for r in table[:3]]]
            mu=np.clip(.1*mu+.9*elite.mean(0),LOW,HIGH)
            sigma=np.maximum(.12*STD,.5*sigma+.5*elite.std(0))
            candidates.extend([elite[0].copy(),mu.copy()])
            history.append(pop)
            write_csv(out/'train.csv',train_rows)
            np.savez(out/'search.npz',weights=history,options=candidates)
            for k in (len(candidates)-2,len(candidates)-1):
                save(out/f'candidate-{k}.json',candidates[k])
            print(i,table[0],round(perf_counter()-start,2),flush=True)
        cases=[*HARD,(SPLIT,44111,.60),(SPLIT,46103,.60),(CROSS,44104,.60),
               (CROSS,46109,.60),(CROSS,46110,.60),('quad_rocks',44108,.60),
               *[(name,k,v) for name in COURSES for k,v in ((0,.60),(47141,.52),(47142,.68),(47143,.60))]]
        table=score(pool,cases,candidates,5,validation)
        write_csv(out/'validation.csv',validation)
    save(out/'policy.json',candidates[table[0]['member']])
    report=dict(seed=SEED,train=len(train_rows),selection=len(validation),jobs=jobs,chosen=table[0],
                candidates=table,elapsed_s=perf_counter()-start)
    (out/'fit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('selected',table[0],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    train(args.out,args.jobs)
