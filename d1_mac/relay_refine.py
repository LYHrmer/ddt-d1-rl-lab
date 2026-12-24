"""Second search preserving the hard cases while rewarding early wheel lift."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from .mixed_eval import write_csv
from .relay_policy import LOW, HIGH, STD, save
from .relay_train import HARD, score, SPLIT, CROSS, COURSES

SEED=984322


def order(r):
    return (r['anchors'],r['passed'],r['stable'],r['lifted'],
            r['early']+.14*r['rear_early']+.008*r['score'])


def refine(source,out,jobs):
    start=perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    data=np.load(source/'search.npz',allow_pickle=False)
    chosen=json.loads((source/'fit.json').read_text())['chosen']['member']
    # Two fixed seeds from the first four generations of the archived first search.
    candidates=[data['options'][chosen],data['weights'][1,8],data['weights'][3,9]]
    train_rows,validation,history=[],[],[]
    rng=np.random.default_rng(SEED)
    mu=candidates[0].copy()
    mu[0]=.003
    mu[1]=.009
    mu[7]=.055
    sigma=STD*.60
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(4):
            z=rng.normal(size=(5,len(mu)))
            pop=np.clip(np.vstack((mu,candidates[-2] if i else candidates[1],mu+sigma*np.vstack((z,-z)))),LOW,HIGH)
            cases=[*HARD,(SPLIT,(44111,46103,44112,44111)[i],.6)]
            table=sorted(score(pool,cases,pop,i,train_rows),key=order,reverse=True)
            elite=pop[[r['member'] for r in table[:3]]]
            mu=np.clip(.14*mu+.86*elite.mean(0),LOW,HIGH)
            sigma=np.maximum(.15*STD,.55*sigma+.45*elite.std(0))
            candidates.extend([elite[0].copy(),mu.copy()])
            history.append(pop)
            write_csv(out/'train.csv',train_rows)
            np.savez(out/'search.npz',weights=history,options=candidates)
            print(i,table[0],round(perf_counter()-start,2),flush=True)
        cases=[*HARD,(SPLIT,44111,.60),(SPLIT,46103,.60),(CROSS,44104,.60),
               (CROSS,46109,.60),(CROSS,46110,.60),('quad_rocks',44108,.60),
               *[(name,k,v) for name in COURSES for k,v in ((0,.60),(47141,.52),(47142,.68),(47143,.60))]]
        table=sorted(score(pool,cases,candidates,4,validation),key=order,reverse=True)
        write_csv(out/'validation.csv',validation)
    save(out/'policy.json',candidates[table[0]['member']])
    report=dict(seed=SEED,train=len(train_rows),selection=len(validation),jobs=jobs,chosen=table[0],
                candidates=table,elapsed_s=perf_counter()-start)
    (out/'fit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('selected',table[0],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    refine(args.source,args.out,args.jobs)
