"""Recover low-speed regressions without moving the two faster knots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .continuous_terrain import cases
from .eight_train import SIGMA,BOUND,sample,batch,save,digest,write_csv

SEED = 265064


def refine(out,jobs):
    t = perf_counter()
    rng = np.random.default_rng(SEED)
    with np.load(out/'final.npz',allow_pickle=False) as d:
        parent = d['eight'].copy()
    anchors = [m for m in cases() if m['route']=='stairs_80' and m['speed']<.625]
    scale = SIGMA*.32
    centre = parent[0].copy()
    candidates = [parent]
    log = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for iteration in range(6):
            noise = rng.standard_normal((5,len(scale)))
            offsets = np.concatenate([noise,-noise])*scale
            xs = np.vstack([centre,parent[0],np.clip(centre+offsets,-BOUND,BOUND)])
            arms = np.repeat(parent[None],len(xs),axis=0)
            arms[:,0] = xs
            specs = [anchors[1],anchors[iteration%2*2]] + [
                sample(rng,v,noise=i==iteration%4,variable=i%2==iteration%2)
                for i,v in enumerate(rng.uniform([.45,.49,.52,.55],[.49,.52,.55,.61]))]
            results = batch(pool,specs,arms)
            utility = np.zeros(len(arms))
            for m,rs in zip(specs,results,strict=True):
                for i,r in enumerate(rs):
                    utility[i] += (80*r['hit']+125*r['park']+20*r['steps']+r['reward']*.4
                                   -65*r['term']-.13*r['impulse'])
                    log.append(dict(iteration=iteration,candidate=i,layout=m['layout'],start=m['start'],
                                    speed=m['speed'],sensor=m.get('sensor_seed',0),**r))
            best = np.argsort(-utility)[:4]
            centre = .30*centre+.70*np.mean(xs[best],axis=0)
            scale = np.maximum(SIGMA*.08,.6*scale+.4*np.std(xs[best],axis=0))
            candidates.append(arms[best[0]].copy())
            print(iteration+1,best[0],round(utility[best[0]]),flush=True)
        write_csv(out/'recovery.csv',log)
        candidates.append(np.vstack([centre,parent[1:]]))
        np.savez(out/'recovery.npz',candidates=candidates)
        # Historical failures are explicit training anchors, never test data.
        dev = anchors+[sample(rng,.45+.17*(i+rng.random())/24,noise=i%3==0,
                              variable=i%2!=0) for i in range(24)]
        results = batch(pool,dev,candidates)
    scores = []
    for i in range(len(candidates)):
        rs = [r[i] for r in results]
        score = {k:sum(r[k] for r in rs) for k in ('park','hit','active','term')}
        score['anchors'] = [r['hit'] for r in rs[:len(anchors)]]
        score['mean_reward'] = float(np.mean([r['reward'] for r in rs]))
        score['value'] = (7*score['park']+6*score['hit']+2*score['active']-3*score['term']
                          +.05*score['mean_reward'])
        scores.append(score)
        print(i,score,flush=True)
    baseline = scores[0]
    allowed = [i for i,s in enumerate(scores) if all(s['anchors']) and
               s['hit']>=baseline['hit'] and s['park']>=baseline['park'] and s['term']<=baseline['term']]
    choice = max(allowed,key=lambda i:scores[i]['value']) if allowed else 0
    save(out/'refined.npz',candidates[choice])
    report = dict(seed=SEED,jobs=jobs,train=len(log),dev=len(results)*len(candidates),selected=choice,
                  scores=scores,elapsed_s=perf_counter()-t,sha256=digest(out/'refined.npz'))
    (out/'recovery.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('selected',choice,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=6)
    args = p.parse_args()
    refine(args.out,args.jobs)
