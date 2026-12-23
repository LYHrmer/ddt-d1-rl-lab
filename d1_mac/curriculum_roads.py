"""Adapt wheel feedback on the ATEC terrain sequence and tougher variants."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from .atec_courses import SEQUENCE
from .curriculum_policy import BASELINE, P, SIZE, save
from .curriculum_train import SEED, SIGMA, draw, step, collect
from .curriculum_rollout import evaluate
from .d435_run import digest
from .mixed_eval import write_csv


def tiles(rng,i,stage):
    # A curriculum of short tiles. Include an easy rehearsal and an
    # out-of-range challenge even when promotion stalls.
    for j,tile in enumerate([2+i%4,6+i%2*2,7+i%2*2,10,11,12,13,2+(i+1)%4]):
        v = .45+.35*((i+j)%8+rng.random())/8.
        factor = (.40,.58,.75,.90,1.)[stage]
        if tile in (11,12,13):
            factor *= {11:.58,12:.82,13:.48}[tile]
        if j==7:
            factor = 1.20 if i%2 else .30
        yield draw(rng,SEQUENCE[tile],v,tile=tile if tile>=6 else None,level=factor)
    for tile in (6+i%2,12+i%2):
        yield draw(rng,SEQUENCE[tile],rng.uniform(.45,.8),tile=tile,level=1.15+.03*(i%3))


def long_batch(pool,rng,w):
    # Run the two arms independently to schedule the four high-relief
    # height fields on eight workers. One update uses all 15 full-size tiles.
    order = [6,7,8,9,2,3,4,5,10,11,12,13,0,1,14]
    specs = [draw(rng,SEQUENCE[i],rng.uniform(.60,.80),tile=i,short=False,noise=.5)
             for i in order]
    eps = rng.normal(size=(len(specs),SIZE))
    eps[:,:P] = 0.
    tasks = [(m,[w+sign*.4*SIGMA*e]) for m,e in zip(specs,eps) for sign in (1,-1)]
    rows = [dict(**m,variant=('plus','minus')[i%2],shared_ticks=0,**r[0])
            for i,((m,_),(r,ticks)) in enumerate(zip(tasks,pool.map(evaluate,tasks),strict=True))]
    differences = np.array([a['reward']-b['reward'] for a,b in zip(rows[::2],rows[1::2],strict=True)])
    g = np.mean(eps*np.tanh(differences[:,None]/10.),axis=0)
    return w+.11*SIGMA*np.tanh(g*6.),rows


def train(out,jobs=8):
    start = perf_counter()
    climb = json.loads((out/'climb.json').read_text())
    if climb['sha256']!=digest(out/'climb.npz') or climb['baseline_sha256']!=digest(BASELINE):
        raise ValueError('Climb phase provenance changed')
    with np.load(out/'climb.npz',allow_pickle=False) as f:
        w = f['curriculum']
    rng = np.random.default_rng(SEED+11)
    m,v = np.zeros((2,SIZE))
    logs,history = [],[]
    stage = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(8):
            specs = list(tiles(rng,i,stage))
            w,rows = step(pool,rng,i,specs,w,m,v,np.arange(SIZE)>=P,1.-.075*i)
            logs.extend(dict(update=i+1,stage=stage,**r) for r in rows)
            rate = float(np.mean([r['hit'] for r in rows[:14]]))
            history.append(dict(stage=stage,rate=rate))
            if rate>=.50:
                stage = min(4,stage+1)
            elif rate<.21:
                stage = max(0,stage-1)
            write_csv(out/'roads.csv',logs)
            print('road',i+1,history[-1],round(perf_counter()-start,2),flush=True)
        save(out/'short.npz',w)
        w,rows = long_batch(pool,rng,w)
        logs.extend(dict(update=9,stage='full',**r) for r in rows)
        write_csv(out/'roads.csv',logs)
    save(out/'final.npz',w)
    report = dict(seed=SEED+11,jobs=jobs,history=history,climb=climb['selected'],
                  steps=len(logs),full=len(rows),total_training=climb['train']+len(logs),
                  development=climb['dev'],elapsed_s=perf_counter()-start,
                  climb_sha256=climb['sha256'],before_sha256=digest(BASELINE),
                  after_sha256=digest(out/'final.npz'))
    (out/'fit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('full tiles',len(rows),'done',report['elapsed_s'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    train(args.out,args.jobs)
