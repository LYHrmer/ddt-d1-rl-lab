"""Re-score policy-search finalists with the contact-phase deployment constraint."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import json
import time
import numpy as np
from .train_sense import record,rollout
from .grip_sense import ROOT,KEYS,Sense,VERSION,dependencies
from .sense_cases import cases,save


def select(work,workers):
    start=time.monotonic()
    ref=dependencies()
    d=json.loads((ROOT/'training.json').read_text())
    candidates=sorted(d['selection'],key=lambda r:-r['score'])[:3]
    weights=[c['dev']['params'] for c in candidates]
    if [0.]*len(KEYS) not in weights:
        weights.append([0.]*len(KEYS))
    dev,old,near=[list(cases(k)) for k in ('validation','hard','near')]
    trials=dev+old+near
    jobs=[(c,z) for c in trials for z in weights]
    stats=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,v in enumerate(pool.map(partial(rollout,actor=Sense),jobs),1):
            stats.append(v)
            if i%80==0:
                print(i,'/',len(jobs),flush=True)
    board=[]
    for z,v in zip(weights,np.array(stats).reshape(len(trials),len(weights),-1).transpose(1,0,2)):
        n0,n1=len(dev),len(dev)+len(old)
        a,b,c=record(z,v[:n0]),record(z,v[n0:n1]),record(z,v[n1:])
        score=.60*a['avg']+.25*b['avg']+.15*c['avg']
        board.append(dict(score=score,dev=a,hard=b,near=c))
        print(score,a['passed'],a['active4'],b['passed'],c['passed'],v[n0:n0+2,1])
    if ref!=dependencies():
        raise ValueError('Changed model')
    best=max(board,key=lambda r:r['score'])
    save(ROOT/'selection.json',dict(board=board,seconds=time.monotonic()-start,rollouts=len(jobs)))
    save(ROOT/'policy.json',dict(version=VERSION,base=ref,keys=KEYS,params=best['dev']['params']))
    print('chosen',best['dev'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    select(a.work,a.workers)
