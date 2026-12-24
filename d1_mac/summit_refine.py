"""Mix long rough approaches into the pitch and support optimization."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .balance_policy import Balance,BOUND,save
from .balance_world import course
from .drive_server import Session
from .mixed_eval import write_csv
from .summit_train import prefix,step,run,ZERO,STD,HARD,SEED


@lru_cache(maxsize=3)
def trail(seed):
    s=Session('fusion',world=course('fusion_trail',seed),balance_weights=ZERO)
    while not s.terminal and s.p.tick<3800 and s.p.d.qpos[0]<s.world.edges[0][0]-2.:
        step(s)
        if s.recovery.phases:
            raise ValueError('Cannot share a prefix with an earlier tall step')
    if s.terminal or s.p.tick>=3800:
        raise RuntimeError(f'Long approach failed before the staircase at {seed}')
    return s


def trial(args):
    seed,long,weights=args
    src=trail(seed) if long else prefix(seed)
    return [run(src,w) for w in weights]


def evaluate(pool,design,weights,log,iteration):
    rows=list(pool.map(trial,[(seed,long,weights) for seed,long in design]))
    for (seed,long),group in zip(design,rows,strict=True):
        for i,r in enumerate(group):
            log.append(dict(iteration=iteration,layout=seed,long=int(long),member=i,**r))
    def values(key):
        return np.array([[r[key] for r in group] for group in rows])
    pitch=values('pitch')
    penalty=(10.*np.maximum(0.,pitch-15.)+3.*values('rms')+
             620.*np.maximum(0.,abs(values('speed')-.68)-.035))
    score=values('reward')-penalty
    scores=score.mean(0)+.30*np.sort(score,axis=0)[:max(1,len(design)//4)].mean(0)
    return [dict(member=i,score=float(scores[i]),passed=int(values('passed')[:,i].sum()),
                 anchors=int(values('full')[:len(HARD),i].sum()),full=int(values('full')[:,i].sum()),
                 pitch=float(pitch[:,i].mean()),rms=float(values('rms')[:,i].mean()),
                 speed=float(values('speed')[:,i].mean()),front=float(values('front_ns')[:,i].mean()),
                 rear=float(values('rear_ns')[:,i].mean()),last_ms=float(values('last_ms')[:,i].min()))
            for i in range(len(weights))]


def rank(r):
    return r['passed'],r['anchors'],r['full'],r['score']


def refine(source,out,jobs):
    start=perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(SEED+1)
    options=np.load(source/'search.npz')['options']
    results=json.loads((source/'fit.json').read_text())
    good=sorted(results['candidates'][1:],key=rank,reverse=True)
    centre=options[results['chosen']['member']]
    if not centre.any():
        centre=options[good[0]['member']]
    keep=[ZERO,*[options[r['member']] for r in good[:3]]]
    sigma=.34*STD
    history=[]
    samples=[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(3):
            z=rng.normal(size=(4,len(centre)))
            proposals=np.clip(np.vstack((centre,ZERO,centre+sigma*np.vstack((z,-z)))),-BOUND,BOUND)
            design=[(k,False) for k in HARD]+[(int(rng.integers(68000,99000)),False)]
            design+=[(35101+i*3+j,True) for j in range(3)]
            table=evaluate(pool,design,proposals,history,i)
            top=sorted(table,key=rank,reverse=True)[:3]
            elite=proposals[[r['member'] for r in top]]
            centre=elite.mean(0)
            sigma=.55*sigma+.45*elite.std(0)
            keep.extend([centre.copy(),elite[0].copy()])
            samples.append(proposals)
            write_csv(out/'long.csv',history)
            print('long',i,top[0],flush=True)
        validation=[]
        design=[(k,False) for k in (*HARD,0,*range(34401,34421))]
        design.extend([(k,True) for k in (0,*range(35501,35507))])
        np.savez(out/'long.npz',weights=samples,options=keep)
        table=evaluate(pool,design,keep,validation,3)
        write_csv(out/'long_validation.csv',validation)
    baseline=table[0]
    def select(r):
        lower=(r['pitch']<baseline['pitch'] and r['front']+r['rear']<baseline['front']+baseline['rear']
               and abs(r['speed']-.68)<.065)
        return r['passed'],r['anchors'],r['full'],lower,r['score']
    winner=max(table,key=select)
    print('chosen',winner,flush=True)
    save(out/'policy.json',keep[winner['member']])
    report=dict(jobs=jobs,train=len(history),validation=len(validation),total_s=perf_counter()-start,
                candidates=table,chosen=winner)
    (out/'long.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=7)
    args=p.parse_args()
    refine(args.source,args.out,args.jobs)
