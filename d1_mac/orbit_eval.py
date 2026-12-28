"""Paired held-out tests. Statistical unit is one uninterrupted three-obstacle route."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import time
import numpy as np
from functools import lru_cache
from .orbit_fit import pick,reward
from .orbit_policy import model,ROOT,fixed,values
from .orbit_world import generate
from .orbit_trial import trial
from .select_phase import save

ARMS=('learned','sense','fixed','calibrated','short','blind','base','mean','avoid')
SIZES={'dev':16,'test':48,'novel':24}


@lru_cache(None)
def network(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def actor(name):
    if name=='sense':
        return 'sense'
    if name=='avoid':
        return lambda x:3
    if name=='fixed':
        return fixed
    if name=='calibrated':
        return lambda x:fixed(x,model()['limits'])
    if name=='learned':
        return None
    if name=='mean':
        return lambda x:int(values(x,model(),risk=0.).argmax())
    return lambda x:pick(x,network(name))


def episode(job):
    scene,name=job
    r=trial(scene,actor(name))
    m=len(scene['sequence'])
    scores=[reward(e) for e in r['events'][:m]]
    r['score']=(sum(scores)-(m-len(scores)))/m
    return r


def paired(job):
    """Reuse deterministic trajectories only when all observed decisions match."""
    scene,arms=job
    runs={}
    reuse={}
    for name in arms:
        # Always integrate the previous and the trained policy separately.
        # For stateless ablations the actor sees the same causal observations
        # until the first disagreement. Then resimulate from the initial state.
        if name not in ('learned','sense'):
            controller=actor(name)
            for other,r in runs.items():
                if all(int(controller(e['obs']))==e['a'] for e in r['events']):
                    reuse[name]=other
                    runs[name]=r
                    break
        if name not in runs:
            runs[name]=episode((scene,name))
    return dict(scene=scene,runs=runs,reused=reuse)


def summary(rows):
    data={}
    for name in rows[0]['runs']:
        runs=[g['runs'][name] for g in rows]
        learned=[g['runs']['learned'] for g in rows]
        joint=[(a,b) for a,b in zip(learned,runs) if a['passed'] and b['passed']]
        diff=np.asarray([[int(a['passed'])-int(b['passed']),a['score']-b['score']] for a,b in zip(learned,runs)])
        boot=diff[np.random.default_rng(423).integers(len(rows),size=(5000,len(rows)))].mean(1)
        data[name]=dict(n=len(rows),passed=sum(r['passed'] for r in runs),
                        states=dict(Counter(r['state'] for r in runs)),
                        options=dict(Counter(i for r in runs for i in r['options'])),
                        decisions=dict(Counter(len(r['events']) for r in runs)),
                        score=float(np.mean([r['score'] for r in runs])),
                        wins=int((diff[:,0]>0).sum()),losses=int((diff[:,0]<0).sum()),
                        gain=diff.mean(0).tolist(),paired_ci95=np.percentile(boot,[2.5,97.5],axis=0).T.tolist(),
                        common=len(joint),**{k:[float(np.mean([pair[i]['end'][k] for pair in joint]))
                                                for i in (0,1)] if joint else [] for k in ('t','joules')})
    return data


def fingerprint():
    return {k:hashlib.sha256((ROOT/(k+'.json')).read_bytes()).hexdigest()
            for k in ('policy','short','blind','base','training')}


def run(stage,workers):
    begin=time.monotonic()
    snapshots=fingerprint()
    arms=ARMS if stage!='dev' else ('learned','calibrated','short')
    scenes=list(generate(stage,SIZES[stage]))
    rows=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,r in enumerate(pool.map(paired,[(s,arms) for s in scenes])):
            rows.append(r)
            if (i+1)%4==0:
                print(stage,len(rows),round(time.monotonic()-begin,1),flush=True)
    if fingerprint()!=snapshots:
        raise RuntimeError('Networks changed during test')
    score=summary(rows)
    for a,r in score.items():
        print(a,r['states'],r['options'],round(r['score'],3),flush=True)
    save(ROOT/(stage+'.json'),dict(weights=snapshots,summary=score,rows=rows))
    if stage=='novel':
        prev=json.loads((ROOT/'test.json').read_text())
        if snapshots!=prev['weights']:
            raise ValueError('Test and novel must use the same models')
        save(ROOT/'combined.json',summary(prev['rows']+rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=SIZES)
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    run(a.stage,a.workers)
