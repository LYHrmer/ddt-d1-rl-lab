"""Equal-work benchmark. Every candidate, seed and complete metric must agree."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import efficient_rollout as fast, robust_audit
from .confidence_train import rollout
from .efficient_reference import BASELINE
from .transfer_train import spec

SEED = 261905


def trials():
    """Fixed trial set independent of training, development and final scores."""
    approaches = list(robust_audit._independent(SEED,8000))
    modes = ('clean','sensor','depth','terrain','combined')
    for j in range(32):
        i = 24*(j%4)+(j//4)*3+j%3
        m = robust_audit._case('bench',*approaches[i],scenario=modes[j%5])
        yield dict(m,sensor_seed=m['noise_seed'])


def slow_train(job):
    path,m = job
    r = rollout((path,0,None,0,spec(m,'bench')))
    return {k:v for k,v in r.items() if k not in
            ('name','sign','group','scenario','seed','speed','x','noise_seed','sensor_seed')}


def slow_pair(job):
    paths,m = job
    return [robust_audit.measure((p,mode,m)) for p,mode in zip(paths,('before','after'))]


def compare(pool,kind,cases,paths,variants,reverse):
    def run(fast_path):
        if fast_path:
            if kind=='train':
                fn,args = fast.train_group,[(m,variants) for m in cases]
            else:
                fn,args = fast.evaluate_group,[(m,('before','after'),variants) for m in cases]
        elif kind=='train':
            fn,args = slow_train,[(p,m) for m in cases for p in paths]
        else:
            fn,args = slow_pair,[(paths,m) for m in cases]
        t = perf_counter()
        result = list(pool.map(fn,args))
        dt = perf_counter()-t
        if fast_path:
            return dt,[r for rs,_ in result for r in rs],sum(n for _,n in result)
        return dt,result if kind=='train' else [r for rs in result for r in rs],0
    a,b = run(reverse),run(not reverse)
    old,new = (b,a) if reverse else (a,b)
    if old[1]!=new[1]:
        i = next(i for i,(a,b) in enumerate(zip(old[1],new[1])) if a!=b)
        raise RuntimeError(f'Benchmark mismatch in {kind} case {cases[i//2]["case"]}, arm {i%2}')
    return dict(before_s=old[0],after_s=new[0],n=len(old[1]),shared_ticks=new[2],reverse=reverse)


def benchmark(root,jobs):
    root.mkdir(parents=True,exist_ok=True)
    cases = list(trials())
    base = fast.velocity(BASELINE)
    eps = np.random.default_rng(SEED).normal(0.,.13,9)
    paths = [root/f'probe{i}.npz' for i in range(2)]
    variants = [base+eps,base-eps]
    for path,w in zip(paths,variants):
        fast.save(path,w)
    info = dict(seed=SEED,jobs=jobs,train=[],audit=[])
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        # Warm a persistent pool. Use two disjoint blocks with the timing order reversed.
        list(pool.map(fast.train_group,[(m,variants) for m in cases[:jobs]]))
        list(pool.map(slow_train,[(paths[0],m) for m in cases[:jobs]]))
        for index,block in enumerate((cases[:16],cases[16:])):
            for kind in ('train','audit'):
                r = compare(pool,kind,block,paths,variants,bool(index))
                info[kind].append(r)
                print(kind,r,flush=True)
    (root/'equal.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    a=p.parse_args()
    benchmark(a.root,a.jobs)
