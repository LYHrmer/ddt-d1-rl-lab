"""Risk-sensitive cross-entropy search on full, closed-loop MuJoCo rollouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from .mixed_eval import write_csv
from .quad_audit import run
from .quad_policy import INIT,STD,LOW,HIGH,save
from .quad_world import COURSES

SEED=917536


def play(arg):
    name,seed,speed,w=arg
    r=run(name,seed,speed,weights=w)
    r.pop('events')
    r.pop('layout')
    r.pop('peak_flex')
    slide=r.pop('slide_mm')
    r['slide']=max(slide,default=0.)
    r['reward']=(600*r['passed']+180*r['stable']+140*min(1.,r['x']/r['goal'])
                 -9*r['roll_deg']-8*r['roll_rms_deg']-4*r['pitch_deg']-5*r['yaw_deg']
                 -420*r['max_y_m']-330*r['speed_rmse']-175*abs(r['mean_mps']-speed)
                 -40*max(0.,speed-r['min_mps']-.25)-1000*r['smooth']
                 -7*(r['targets']-r['lifted'])-9*(r['targets']-r['aligned'])-.10*min(r['slide'],200))
    return r


def batch(pool,design,options,generation,history):
    plan=[(name,seed,s,w) for name,seed,s in design for w in options]
    rows=list(pool.map(play,plan))
    for i,r in enumerate(rows):
        history.append(dict(generation=generation,member=i%len(options),**r))
    table=[]
    for j in range(len(options)):
        cases=rows[j::len(options)]
        rewards=np.array([r['reward'] for r in cases])
        score=.64*rewards.mean()+.36*np.sort(rewards)[:max(1,len(cases)//4)].mean()
        table.append(dict(member=j,score=float(score),passed=sum(r['passed'] for r in cases),
                          stable=sum(r['stable'] for r in cases),lifted=sum(r['lifted'] for r in cases),
                          targets=sum(r['targets'] for r in cases),max_y=max(r['max_y_m'] for r in cases),
                          roll=float(np.mean([r['roll_deg'] for r in cases]))))
    return sorted(table,key=lambda r:(r['passed'],r['stable'],r['score']),reverse=True)


def train(out,jobs,rounds=7):
    out.mkdir(exist_ok=False,parents=True)
    start=perf_counter()
    rng=np.random.default_rng(SEED)
    history=[]
    winners=[INIT.copy()]
    mu,sigma=INIT.copy(),STD.copy()
    pop=[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(rounds):
            noise=rng.normal(size=(4,len(mu)))
            options=np.clip(np.vstack((mu,winners[-1],mu+sigma*np.vstack((noise,-noise)))),LOW,HIGH)
            names=['quad_rocks','quad_split','quad_bank','quad_cross' if i%2 else 'quad_rocks']
            speeds=rng.choice([.52,.56,.60,.60,.64,.68],size=len(names))
            design=[(n,int(rng.integers(41001,41999)),float(v)) for n,v in zip(names,speeds,strict=True)]
            table=batch(pool,design,options,i,history)
            print(i,design,table[0],round(perf_counter()-start,2),flush=True)
            elite=options[[r['member'] for r in table[:3]]]
            mu=.25*mu+.75*elite.mean(0)
            sigma=np.maximum(.24*STD,.60*sigma+.40*elite.std(0))
            winners.append(elite[0].copy())
            pop.append(options)
            write_csv(out/'training.csv',history)
        winners.append(mu)
        np.savez(out/'search.npz',weights=pop,options=winners)
        validation=[]
        design=[(k,seed,v) for k in COURSES for seed,v in ((0,.60),(42041,.54),(42042,.60),(42043,.66))]
        table=batch(pool,design,winners,rounds,validation)
        write_csv(out/'validation.csv',validation)
    save(out/'policy.json',winners[table[0]['member']])
    report=dict(seed=SEED,rounds=rounds,jobs=jobs,train=len(history),selection=len(validation),
                elapsed_s=perf_counter()-start,chosen=table[0],candidates=table)
    (out/'fit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('chosen',table[0],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    train(args.out,args.jobs)
