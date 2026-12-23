"""Small, speed-only antithetic updates to a frozen D1 stair controller."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .d435_run import digest
from .efficient_rollout import BASELINE, save, train_group, velocity
from .mixed_eval import write_csv

SEED = 261901
BANDS = ((.45,.55),(.55,.75),(.607,.62),(.75,.80))
SIGMA = np.tile([.115,.16,.081],3)
SCENARIOS = ('clean','sensor','depth','terrain','combined')


def cases(rng,step,dev=False):
    # Keep the speed strata balanced. Change the task on each visit; give the two
    # policies identical geometry, P1 actor, sensor sequence, start and command.
    for j in range(8):
        low,high = BANDS[j%4]
        mode = ('clean' if j<4 and (dev or step%2) else
                SCENARIOS[1+(j%4+step+int(j>=4))%4])
        seed = int(rng.integers(10**7,10**9))
        yield dict(speed=float(rng.uniform(low,high)),start=float(rng.uniform(-.35,.35)),
                   seed=41+(j+step)%3,scenario=mode,noise_seed=seed,sensor_seed=seed)


def directions(rng,batch):
    """Perturb only the speed anchors that actually contribute at this command."""
    eps = rng.standard_normal((len(batch),9))
    for m,e in zip(batch,eps):
        v = m['speed']
        if v>=.60:
            e[:3] = 0.
        if v<=.545 or v>=.75:
            e[3:6] = 0.
        if v<=.68:
            e[6:] = 0.
    return eps


def collect(pool,batch,weights,labels):
    # Dispatch longer runs first. Restore the original pairing order before any
    # gradient reduction so the result is independent of worker completion order.
    order = sorted(range(len(batch)),key=lambda i:batch[i]['speed'])
    tasks = [(batch[i],weights[i]) for i in order]
    results = [None]*len(order)
    ticks = 0
    for i,(rs,prefix) in zip(order,pool.map(train_group,tasks),strict=True):
        ticks += prefix*(len(rs)-1)
        results[i] = [dict(**batch[i],variant=name,shared_ticks=prefix,**r)
                      for name,r in zip(labels,rs,strict=True)]
    return results,ticks


def utility(row):
    # Keep the previous handover and speed objective. Penalize additional
    # edge support on the rear axle while the speed feedback is active.
    return row['reward']-.95*(row['rear'] or 0.)


def select(group):
    fast = [r for r in group if r['speed']>=.75 and r['hit']]
    nominal = [r for r in group if r['scenario']=='clean']
    def misses(rows):
        return sum(not r['hit'] for r in rows)
    margin = sum(max(0.,z-np.mean([r[k] for r in fast]))
                 for k,z in [('edge2',27.),('edge3',21.)]) if fast else 100.
    return [misses(nominal),sum(not r['park'] for r in group),misses(group),
            sum(r['hit'] and abs(r['bias'])>5. for r in group),
            float(margin-np.mean([utility(r) for r in group]))]


def train(out,jobs=8,updates=12):
    if min(jobs,updates)<1:
        raise ValueError('Jobs and updates must be positive')
    out.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(SEED)
    base = velocity(BASELINE)
    x,m,v = np.zeros((3,9))
    candidates = {'incumbent':base}
    saved_ticks = 0
    log = []
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(1,updates+1):
            batch = list(cases(rng,i))
            eps = directions(rng,batch)
            f = (updates-i)/max(1,updates-1)
            center = base+SIGMA*x
            probes = [[center+sign*SIGMA*(.45+.55*f)*e for sign in (1,-1)] for e in eps]
            result,ticks = collect(pool,batch,probes,['plus','minus'])
            saved_ticks += ticks
            log.extend(dict(update=i,**r) for pair in result for r in pair)
            diff = np.array([utility(a)-utility(b) for a,b in result])
            g = (np.tanh(diff/2.)[:,None]*eps).mean(axis=0)
            if not np.isfinite(g).all():
                raise FloatingPointError('Nonfinite speed gradient')
            m,v = .72*m+.28*g,.96*v+.04*g*g
            x = np.clip(.99*x+(.10+.18*f)*(m/(1.-.72**i))/
                        (np.sqrt(v/(1.-.96**i))+1.e-8),-2.,2.)
            if i%4==0 or i==updates:
                name = f'step-{i:02}'
                candidates[name] = base+SIGMA*x
                save(out/(name+'.npz'),candidates[name])
                write_csv(out/'training.csv',log)
                print(name,'hits',sum(r['hit'] for r in log),len(log),
                      'elapsed',round(perf_counter()-start,2),flush=True)
        training_s = perf_counter()-start
        # Evaluate the incumbent and all checkpoints on shared trajectories.
        rng = np.random.default_rng(SEED+1)
        dev = [s for i in range(1,6) for s in cases(rng,i,dev=True)]
        rows,ticks = collect(pool,dev,[list(candidates.values())]*len(dev),list(candidates))
        flat = [r for group in rows for r in group]
        ranks = {key:select([r for r in flat if r['variant']==key]) for key in candidates}
        chosen = min(ranks,key=ranks.get)
        save(out/'final.npz',candidates[chosen])
        write_csv(out/'development.csv',flat)
    total = perf_counter()-start
    report = dict(seed=SEED,jobs=jobs,updates=updates,parameters=9,
                  training_s=training_s,selection_s=total-training_s,fit_s=total,
                  training_n=len(log),dev_n=len(flat),dev_cases=len(dev),
                  train_saved_ticks=saved_ticks,dev_saved_ticks=ticks,selected=chosen,
                  ranks=ranks,initial_sha256=digest(BASELINE),sha256=digest(out/'final.npz'),
                  weights={name:w.tolist() for name,w in candidates.items()})
    (out/'fit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('selected',chosen,training_s,total,flush=True)
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    train(args.out,args.jobs)
