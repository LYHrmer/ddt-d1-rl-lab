"""Return-based curriculum on randomized climbs, then full ATEC terrain families."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from .curriculum_policy import BASELINE, P, SIZE, N_PLAN, save
from .curriculum_rollout import evaluate
from .d435_run import digest
from .mixed_eval import write_csv

SEED = 263032
SIGMA = np.r_[np.repeat([.135,.17,.24,.18,.29,.29],N_PLAN)*
              np.tile([1.,.9,.8,.7,.65,.6,.7,.65,.65,.65],6),np.full(SIZE-P,.24)]


def initial():
    # Warm start from low-dimensional timing probes, then optimize all
    # signed changes from paired rewards. No route or step IDs in the actor.
    w = np.zeros(SIZE)
    gain = w[:P].reshape(6,-1)
    gain[0,[0,2,4]] = [.31,.03,.13]
    gain[1,[0,1,4]] = [.51,.31,.13]
    gain[2,0] = .54
    return w


def draw(rng,tag,v,h=0.,*,uneven=0.,mixed=False,level=1.,tile=None,short=True,noise=.3):
    grade = 0.
    heights = gaps = ()
    if h:
        heights = tuple(map(float,h+rng.uniform(-uneven,uneven,4)))
        width = min(.054,uneven*5.)
        gaps = tuple(map(float,.3+rng.uniform(-width,width,3)))
        if mixed:
            grade = float(rng.choice([-1.,1.])*rng.uniform(3.,8.+6*level))
    return dict(group=tag,kind=('mixed' if mixed else 'stairs') if h else tag,
                seed=int(rng.integers(41,44)),scenario='sensor' if rng.random()<noise else 'clean',
                start=float(rng.uniform(-.26,.26)),speed=float(v),grade=grade,
                noise_seed=int(rng.integers(10**6,10**8)) if tile is None else tile,
                sensor_seed=int(rng.integers(300000000,400000000)),heights=heights,gaps=gaps,
                level=float(level),short=short)


def stair_batch(rng,i,stage):
    # Four rehearsals, eight frontier examples and four exploration examples.
    top = (.062,.068,.073,.080,.085)[stage]
    for j in range(16):
        v = .45+.35*((j+3*i)%16+rng.random())/16.
        if j<4:
            yield draw(rng,'rehearsal',v,(.05,.06,.06,.07)[j],mixed=j==2)
        elif j<12:
            mixed = (i+j)%4==0
            yield draw(rng,'frontier',v,top if j%2 else rng.uniform(max(.058,top-.009),top),
                       uneven=.0015*stage if j%3==0 else 0.,mixed=mixed,level=stage/4)
        elif j==12:
            yield draw(rng,'hard',v,.080)
        elif j==13:
            yield draw(rng,'hard',v,.070,uneven=.011,mixed=True)
        elif j==14:
            yield draw(rng,'hard',v,rng.uniform(.087,.110),uneven=.005,mixed=i%3==0)
        else:
            yield draw(rng,'hard',v,.078,uneven=.009,mixed=True,noise=.65)


def stair_dev():
    rng = np.random.default_rng(SEED+5)
    for tag,h,jitter,mix in [('base',.05,0.,False),('60',.06,0.,False),('70',.07,0.,False),
                             ('80',.08,0.,False),('mixed',.06,0.,True),
                             ('irregular',.064,.012,True),('tall',.09,.007,False)]:
        n = 4 if tag in ('base','tall') else 12
        for j in range(n):
            yield draw(rng,tag,.45+.35*(j+rng.random())/n,h,uneven=jitter,mixed=mix,noise=.5)


def collect(pool,specs,policies,labels):
    order = sorted(range(len(specs)),key=lambda j:specs[j]['speed']/(1 if specs[j]['kind']=='stairs' else 2))
    results = [None]*len(order)
    tasks = [(specs[j],policies[j]) for j in order]
    for j,(rows,ticks) in zip(order,pool.map(evaluate,tasks),strict=True):
        results[j] = [dict(**specs[j],variant=k,shared_ticks=ticks,**r)
                      for k,r in zip(labels,rows,strict=True)]
    return [r for pair in results for r in pair]


def step(pool,rng,i,specs,w,m,v,active,fade):
    eps = rng.normal(size=(len(specs),SIZE))
    eps[:,~active] = 0.
    delta = eps*SIGMA*fade
    rows = collect(pool,specs,[[w+d,w-d] for d in delta],['plus','minus'])
    r = np.array([a['reward'] for a in rows]).reshape(-1,2)
    g = np.mean(eps*np.tanh((r[:,0]-r[:,1])[:,None]/10.),axis=0)
    m[:] = .65*m+.35*g
    v[:] = .94*v+.06*g*g
    direction = (m/(1.-.65**(i+1)))/(np.sqrt(v/(1.-.94**(i+1)))+1.e-8)
    return w+(.07+.15*fade)*SIGMA*direction,rows


def advance(stage,rate):
    if rate>=.50:
        return min(4,stage+1)
    if rate<.18:
        return max(0,stage-1)
    return stage


def rank(rows):
    def hits(group):
        return sum(r['hit'] for r in rows if r['group']==group)
    return [hits('base'),sum(r['hit'] for r in rows),hits('70')+hits('80'),
            sum(r['active'] for r in rows),float(np.mean([r['reward'] for r in rows]))]


def stairs(out,jobs,updates=20):
    out.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    rng = np.random.default_rng(SEED)
    w = initial()
    m,v = np.zeros((2,SIZE))
    stage = 0
    logs,history,options = [],[],{}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(updates):
            specs = list(stair_batch(rng,i,stage))
            w,rows = step(pool,rng,i,specs,w,m,v,np.arange(SIZE)<P,1.-.7*i/max(1,updates-1))
            logs.extend(dict(update=i+1,stage=stage,**r) for r in rows)
            rate = float(np.mean([r['hit'] for r in rows if r['group']=='frontier']))
            history.append(dict(update=i+1,stage=stage,rate=rate))
            if (i+1)%2==0:
                stage = advance(stage,.5*(rate+history[-2]['rate']))
            if (i+1)%5==0 or i+1==updates:
                label = f'climb-{i+1:02}'
                options[label] = w.copy()
                save(out/(label+'.npz'),w)
                write_csv(out/'climb.csv',logs)
            print('climb',i+1,'level',history[-1]['stage'],'rate',round(rate,3),
                  'elapsed',round(perf_counter()-start,2),flush=True)
        fit_s = perf_counter()-start
        specs = list(stair_dev())
        dev = collect(pool,specs,[list(options.values())]*len(specs),list(options))
        write_csv(out/'climb_dev.csv',dev)
        ranks = {k:rank([r for r in dev if r['variant']==k]) for k in options}
        best = max(ranks,key=ranks.get)
        save(out/'climb.npz',options[best])
        report = dict(seed=SEED,train=len(logs),dev=len(dev),selected=best,ranks=ranks,
                      history=history,train_s=fit_s,elapsed_s=perf_counter()-start,jobs=jobs,
                      baseline_sha256=digest(BASELINE),sha256=digest(out/'climb.npz'))
        (out/'climb.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(best,ranks,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    stairs(args.out,args.jobs)
