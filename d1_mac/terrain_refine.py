"""Calibrate smooth speed response with crossed speed, height and approach strata."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .curriculum_train import draw
from .d435_run import digest
from .mixed_eval import write_csv
from .terrain_policy import BASELINE, SHAPE, save, validate
from .terrain_train import collect, evaluate, initial

SEED = 264355


def candidates():
    # Smooth quadratic interpolation through low, middle and high speed probes.
    # Endpoints seed exploration only. No speed bands in the policy.
    w = np.zeros(SHAPE)
    w[:,0,0] = [0.,0.,.49]
    w[:,1,0] = [.64,.72,.80]
    w[:,1,3] = [-.24,0.,-.80]
    priors = initial()
    def interpolate(low,mid,fast):
        z = np.zeros(SHAPE)
        curve = .5*(low+fast)-mid
        z[:,:,0] = mid+.5*curve
        z[:,:,1] = .5*(fast-low)
        z[:,:,2] = curve
        return z
    response = interpolate(np.zeros((3,7)),np.zeros((3,7)),w[:,:,0])
    response += interpolate(np.zeros((3,7)),np.array([[0,0,.10,.08,0,0,0],
        [0,0,.17,.13,0,0,0],[.24,.13,.49,.30,0,.2,0]]),np.zeros((3,7)))
    response[:,:,3] = w[:,:,3]
    response[0,1,3] = 0.
    response[2,1,3] = -.57
    delayed = response.copy()
    delayed[:,1,0] += [.08,.12,.12]
    delayed[:,2,0] += [.10,.04,.06]
    delayed[2,1,3] -= .16
    return dict(smooth=response,lead=delayed,blend=.65*response+.35*priors)


def crossed(rng,n):
    for k,h in enumerate((.060,.070,.080,.067)):
        strata = rng.permutation(n)
        for j,b in enumerate(strata):
            v = .45+.35*(b+rng.random())/n
            mixed = j%(2 if k==3 else 4)==0
            item = draw(rng,('60','70','80','uneven')[k],v,h,
                        mixed=mixed,uneven=.014 if k==3 else 0.,noise=.7)
            if j%3!=2:
                item['gaps'] = tuple(map(float,rng.uniform(.265,.345,3)))
            yield item


def train(out,source,jobs=6,updates=8):
    out.mkdir(exist_ok=False,parents=True)
    start = perf_counter()
    with np.load(source,allow_pickle=False) as data:
        first = validate(data['traction'])
    options = candidates()
    w = options['smooth'].copy()
    rng = np.random.default_rng(SEED)
    trace = []
    # Refine bias and continuous velocity response using smaller perturbations.
    std = np.outer([.095,.14,.19,.15,.17,.19,.13],[1.,.9,.85,.6,.25,.22,.2,.25,.25])
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for step in range(updates):
            tasks = list(crossed(rng,6))
            eps = rng.normal(size=(len(tasks),*SHAPE))
            for j,t in enumerate(tasks):
                if t['group']!='uneven':
                    eps[j,np.arange(3)!=j//6] = 0.
            pairs = [[w+e,w-e] for e in eps*std*(1.-.6*step/updates)]
            rows = collect(pool,tasks,pairs,['plus','minus'])
            trace.extend(dict(update=step+1,**r) for r in rows)
            diff = np.array([a['reward']-b['reward'] for a,b in zip(rows[::2],rows[1::2],strict=True)])
            gradient = np.sum(eps*np.tanh(diff[:,None,None,None]/25.),axis=0)/6.
            w += .55*std*np.clip(gradient,-1.,1.)
            if step+1==updates or step+1==updates//2:
                options[f'fit{step+1}'] = w.copy()
            print(step+1,'hits',sum(r['hit'] for r in rows),'elapsed',round(perf_counter()-start,1),flush=True)
        write_csv(out/'training.csv',trace)
        options.update(first=first,parent=np.zeros(SHAPE))
        dev = list(crossed(np.random.default_rng(SEED+1),18))
        scores = evaluate(pool,dev,options,out,'development')

        def utility(s):
            hit,park,active,steps,reward = s
            return 4*hit+4*park+active+.1*steps+.003*reward

        keys = [max(options,key=lambda k:utility(scores[k][tag])) for tag in ('60','70','80')]
        combo = np.array([options[k][j] for j,k in enumerate(keys)])
        scores.update(evaluate(pool,dev,{'joint':combo},out,'joint'))
        options['joint'] = combo

    def objective(k):
        return sum(utility(s)-4*max(0,scores['parent'][g][1]-s[1]) for g,s in scores[k].items())

    best = max(options,key=objective)
    for name,weights in options.items():
        save(out/(name+'.npz'),weights)
    save(out/'final.npz',options[best])
    report = dict(seed=SEED,updates=updates,jobs=jobs,combined=keys,selected=best,scores=scores,
                  train=len(trace),development=len(dev)*len(options),elapsed_s=perf_counter()-start,
                  before_sha256=digest(BASELINE),first_sha256=digest(source),after_sha256=digest(out/'final.npz'))
    (out/'fit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('selected',best,keys,report['elapsed_s'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=6)
    a = p.parse_args()
    train(a.out,a.source,a.jobs)
