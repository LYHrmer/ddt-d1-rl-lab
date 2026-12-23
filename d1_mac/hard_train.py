"""Paired policy-gradient estimates on rolling camera observations near the low-speed stall."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .confidence_holdout import cases
from .d435_run import digest
from .hard_policy import BASELINE, SIZE, save
from .hard_rollout import train_group
from .mixed_eval import write_csv
from .robust_env import geometry

SEED = 262001
SCALE = np.array([.54,.36,.24,.24,.54,.24,.32,.22,.32,.22])
MODES = ('terrain','combined')


@lru_cache(maxsize=1)
def anchor():
    return next(m for m in cases('combined') if m['case']==6570)


def layouts(first,count):
    """Sample neighbouring geometry, independent of policy outcomes."""
    def vec(seed):
        h,d = geometry('terrain',seed)
        return np.array([*h,*d])
    target = vec(anchor()['noise_seed'])
    widths = np.array([.004]*4+[.015]*3)
    ids = range(first,first+10000)
    return sorted(ids,key=lambda seed:np.linalg.norm((vec(seed)-target)/widths))[:count]


def example(group,mode,speed,start,noise,sensor,actor):
    return dict(group=group,scenario=mode,speed=float(speed),start=float(start),
                noise_seed=noise,sensor_seed=sensor,seed=actor)


def nearby(rng,mode,layout=None,*,exact=False,actor=42):
    m = anchor()
    noise = m['noise_seed'] if layout is None else layout
    if exact:
        return example('anchor',mode,m['speed'],m['start'],noise,noise,m['seed'])
    return example('local' if layout is None else 'geometry',mode,
                   m['speed']+rng.uniform(-.013,.013),m['start']+rng.uniform(-.032,.032),
                   noise,int(rng.integers(1000000,200000000)),actor)


def development():
    rng = np.random.default_rng(SEED+1)
    for mode in MODES:
        yield nearby(rng,mode,exact=True)
        for j in range(15):
            yield nearby(rng,mode,actor=42 if j<11 else 41+2*(j%2))
    for j,seed in enumerate(layouts(262080000,16)):
        yield nearby(rng,MODES[j%2],seed)
    for j in range(16):
        v = rng.uniform(.45,.64) if j%2==0 else rng.uniform(.75,.80)
        noise = 262090000+j
        yield example('guard','clean' if j<12 else 'sensor',v,rng.uniform(-.35,.35),
                      noise,noise,41+j%3)


def sample(rng,i,neighbours):
    for j in range(8):
        mode = MODES[(i+j)%2]
        yield nearby(rng,mode,neighbours[2*i+j-6] if j>=6 else None,
                     exact=j==0,actor=41+i%3 if j in (5,7) else 42)


def utility(r):
    # Keep the incumbent's active crossing, speed, impact and pitch terms.
    # For a failed lift, reward motion toward the target rather than time
    # spent pushing against a riser. Only simulator-side rewards see contacts.
    v = r['speed']
    def ratio(value,goal):
        return np.clip((value or 0.)/goal,0.,1.)
    return float(np.clip(r['reward'],-110.,70.)+
                 10.*ratio(r['third_dx_mm'],180.*v)+9.*ratio(r['third_wheel_mm'],260.*v)
                 +6.*ratio(r['target_front_ns'],25.)+5.*ratio(r['target_rear_ns'],18.)
                 -.075*(r['gap3_ms'] if r['gap3_ms'] is not None else 180.)
                 -.36*min(65.,max(0.,-r['jx4']))-.05*min(180.,r['rear3_contact_ms']))


def collect(pool,batch,weights,labels):
    order = sorted(range(len(batch)),key=lambda i:batch[i]['speed'])
    tasks = [(batch[i],weights[i]) for i in order]
    rows = [None]*len(batch)
    saved = 0
    for i,(result,n) in zip(order,pool.map(train_group,tasks),strict=True):
        saved += n*(len(labels)-1)
        records = [dict(**batch[i],variant=name,shared_ticks=n,**r)
                   for name,r in zip(labels,result,strict=True)]
        for r in records:
            r['objective'] = utility(r)
        rows[i] = records
    return rows,saved


def rank(rows):
    # Require both anchor conditions and guard runs, then rank neighbouring trials.
    def missed(group):
        return sum(not r['hit'] for r in rows if r['group']==group)
    return [missed('guard'),missed('anchor'),missed('local')+missed('geometry'),
            sum(not r['hit'] or abs(r['bias'])>5. for r in rows),
            -float(np.mean([r['objective'] for r in rows]))]


def train(root,jobs=8,updates=16):
    if min(jobs,updates)<1:
        raise ValueError('Expected positive jobs and updates')
    root.mkdir(exist_ok=False,parents=True)
    start = perf_counter()
    rng = np.random.default_rng(SEED)
    seeds = layouts(262060000,2*updates)
    x,m,v = np.zeros((3,SIZE))
    checkpoints = {'incumbent':x.copy()}
    logs = []
    saved = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(updates):
            f = 1.-i/max(1,updates-1)
            batch = list(sample(rng,i,seeds))
            eps = rng.standard_normal((len(batch),SIZE))
            probes = [[SCALE*(x+sign*(.24+.76*f)*e) for sign in (1,-1)] for e in eps]
            pairs,ticks = collect(pool,batch,probes,('plus','minus'))
            saved += ticks
            logs.extend(dict(update=i+1,**r) for pair in pairs for r in pair)
            diff = np.array([a['objective']-b['objective'] for a,b in pairs])
            g = (np.tanh(diff/14.)[:,None]*eps).mean(axis=0)
            m,v = .68*m+.32*g,.94*v+.06*g*g
            x = np.clip(.993*x+(.075+.255*f)*(m/(1.-.68**(i+1)))/
                        (np.sqrt(v/(1.-.94**(i+1)))+1.e-8),-2.5,2.5)
            if (i+1)%4==0 or i+1==updates:
                label = f'step-{i+1:02}'
                checkpoints[label] = SCALE*x
                save(root/(label+'.npz'),checkpoints[label])
                write_csv(root/'training.csv',logs)
                print(label,'hits in last 64 probes',sum(r['hit'] for r in logs[-64:]),
                      'elapsed',round(perf_counter()-start,2),flush=True)
        training_s = perf_counter()-start
        dev = list(development())
        rows,ticks = collect(pool,dev,[list(checkpoints.values())]*len(dev),list(checkpoints))
        flat = [r for group in rows for r in group]
        ranks = {k:rank([r for r in flat if r['variant']==k]) for k in checkpoints}
        selected = min(ranks,key=ranks.get)
        save(root/'final.npz',checkpoints[selected])
        write_csv(root/'development.csv',flat)
    fit = perf_counter()-start
    report = dict(seed=SEED,development_seed=SEED+1,jobs=jobs,updates=updates,parameters=SIZE,
                  training_n=len(logs),dev_cases=len(dev),dev_n=len(flat),training_s=training_s,
                  selection_s=fit-training_s,fit_s=fit,train_saved_ticks=saved,dev_saved_ticks=ticks,
                  ranks=ranks,selected=selected,weights={k:w.tolist() for k,w in checkpoints.items()},
                  before_sha256=digest(BASELINE),sha256=digest(root/'final.npz'))
    (root/'fit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('selected',selected,ranks,fit,flush=True)
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    train(args.out,args.jobs)
