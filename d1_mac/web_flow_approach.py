"""Cross-speed CEM transfer to the browser's sparse-depth camera and WASM physics.

The first round includes the native Range weights as a prior. Subsequent
generations train on neighbouring commands. The evaluator alone sees course
identity, true coordinates, and the reset/stop condition.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from .web_flow import HERE, OUT, RANGE, scene, sha, simulate

SEED = 6325
PRIOR = HERE/'results/range/policy.json'
ANCHORS = (.6075,.6175,.6325)
NEAR = ((.607,.617,.632),(.608,.618,.633))
STD = np.array([.12,.11,.10,.09,.12,.07,.09,2.,1.3,2.])
BOUND = np.array([.30,.24,.20,.20,.22,.14,.16,4.,3.,4.])
PREFIX = 5.25


def policy(w):
    return dict(version='D1-flow-web-v1',parameters=dict(approach=dict(weights=w.tolist())))


def score(row):
    return (1800*row['stable'] + 400*row['passed'] + 35*row['early'] + 55*row['rear_early']
            - 12*row['yaw_deg'] - 10*row['pitch_deg'] - 5*row['roll_deg']
            - 400*row['max_y_m'] - 1400*row['speed_rmse'] - 8*row['time_s'])


def ranking(rows):
    value=[score(r) for r in rows]
    return (sum(r['stable'] for r in rows), .55*min(value)+.45*float(np.mean(value)))


def optimize(measure):
    prior = np.array(list(json.loads(PRIOR.read_bytes())['parameters'].values()))
    rng = np.random.default_rng(SEED)
    pop = np.clip(np.vstack([prior,np.zeros(10),prior*.5,
                             prior+STD*rng.normal(size=(9,10)),STD*rng.normal(size=(12,10))]),
                  -BOUND,BOUND)
    rows = measure('probe',pop,ANCHORS,PREFIX)
    order = sorted(range(len(pop)),key=lambda j:ranking(rows[j]),reverse=True)
    elites = pop[order[:4]]
    finalists = [prior]
    mu,sd = elites.mean(axis=0),.46*STD
    for i,speeds in enumerate((*NEAR,ANCHORS)):
        eps = rng.normal(size=(3,10))
        pop = np.clip(np.vstack([elites[0],mu,mu+sd*np.vstack([eps,-eps])]),-BOUND,BOUND)
        rows = measure('cem'+str(i),pop,speeds,PREFIX)
        order = sorted(range(len(pop)),key=lambda j:ranking(rows[j]),reverse=True)
        elites = pop[order[:3]]
        finalists.append(next(w for w in elites if not any(np.array_equal(w,a) for a in finalists)))
        mu = .25*mu+.75*elites.mean(axis=0)
        sd = np.maximum(.1*STD,.6*sd+.4*elites.std(axis=0))
    speeds = ANCHORS + NEAR[0] + NEAR[1] + (.6,.62)
    rows = measure('selection',np.array(finalists),speeds,None)
    def rank(j):
        trials=rows[j]
        return (sum(r['stable'] for r in trials[:3]),*ranking(trials))
    best = max(range(len(finalists)),key=rank)
    if not all(r['stable'] for r in rows[best][:3]):
        raise ValueError('No finalist recovered all three target speeds')
    return policy(finalists[best])['parameters']['approach'],best


def train(site,out,jobs,*,verify=False):
    route=scene('quad_cross',52101)
    archive=out/'approach-training.json'
    saved=json.loads(archive.read_bytes())['batches'] if verify else {}
    batches={}
    with ThreadPoolExecutor(jobs) as pool:
        def measure(name,pop,speeds,limit):
            options=[policy(w) for w in pop]
            tasks=[(i,v) for i in range(len(options)) for v in speeds]
            if name in saved:
                rows=saved[name]['rows']
            else:
                env=os.environ.copy()
                env.pop('D1_FLOW_LIMIT',None)
                if limit is not None:
                    env['D1_FLOW_LIMIT']=str(limit)
                def run(job):
                    i,v=job
                    pair,=simulate(site,[route],v,['a'],{'a':options[i]},env=env)
                    return pair['a']
                rows=list(pool.map(run,tasks))
            for (_,v),row in zip(tasks,rows,strict=True):
                if (row['layout'],row['speed'])!=(route['layout'],v):
                    raise ValueError('Mismatched approach trial')
            batches[name]=dict(options=pop.tolist(),speeds=list(speeds),limit_m=limit,rows=rows)
            print(name,len(rows),'stable',sum(r['stable'] for r in rows),flush=True)
            return [rows[i:i+len(speeds)] for i in range(0,len(rows),len(speeds))]
        winner,chosen=optimize(measure)
    result=dict(seed=SEED,native_prior_sha256=sha(PRIOR),range_sha256=sha(RANGE),chosen=chosen,
                trials=sum(len(b['rows']) for b in batches.values()),batches=batches)
    path=out/'approach-policy.json'
    if verify:
        if winner!=json.loads(path.read_bytes()) or result!=json.loads(archive.read_bytes()):
            raise ValueError('Different search or training result')
    else:
        out.mkdir(parents=True,exist_ok=True)
        archive.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
        path.write_text(json.dumps(winner,allow_nan=False,indent=2)+'\n')
    print('selected',chosen,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site',type=Path)
    parser.add_argument('--jobs',type=int,default=4,choices=range(1,7))
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    train(args.site,args.out,args.jobs,verify=args.verify)
