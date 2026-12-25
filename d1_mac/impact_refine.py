"""Refine the pitched branch on the six misses and guard against overcorrection."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from .jump_impact import SCALE
from .jump_impact_train import init,trial,make_cases
from .jump_train import write
from .power_stress import varied
from .recovery_eval import run

# Two older disturbed landings, added as anchors after exploratory training.
GUARD = (22,18)
CHECK = (0,1,2,3,4,5,10,13,17,18)


def reward(task):
    x,ids = task
    losses = []
    for k in ids:
        t = trial(k)
        r = t.rollout(([0.]*len(x),x))
        if r is None:
            losses.append(150.)
            continue
        g,settle,tilt,e,peak,v,late,bounce,speed,end,gap = r
        a,b,c,base = t.ref[:4]
        loss = (3*g+12*max(0.,g-a+.035)+20*settle+40*max(0.,settle-.245)
                + 16*(settle>.288)+.75*tilt+6*max(0.,tilt-c)+late+6*bounce+2.5*v
                + 2.5*speed+5*end+.045*(e-base)+.3*max(0.,e-base)
                + .003*max(0.,peak-2700)+540*max(0.,t.ref[-1]+.0006-gap))
        losses.append(loss)
    return -float(.72*np.mean(losses)+.28*max(losses))


def train(args):
    start = time.monotonic()
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    rows = make_cases(args.site,args.cache)
    guards = list(varied())
    rows += run(args.site,'varied',False,rows=[guards[k] for k in GUARD],baseline='recovery')
    cache = args.cache.with_name(args.cache.stem+'_guard.json')
    cache.write_text(json.dumps(rows))
    rng = np.random.default_rng(args.seed)
    s = np.array(SCALE)
    mean = np.array(json.loads(args.start.read_text())['residual'])
    sd = .27*s
    history = []
    with mp.get_context('spawn').Pool(args.workers,initializer=init,initargs=(cache,)) as pool:
        best = initial = pool.apply(reward,((mean,CHECK),))
        for i in range(args.rounds):
            batch = [i%6,(i+3)%6,CHECK[6+i%4]]
            generation = rng.normal(mean,sd,(args.population,len(s))).clip(-3*s,3*s)
            generation[0] = mean
            returns = pool.map(reward,[(v,batch) for v in generation],chunksize=1)
            elite = generation[np.argsort(returns)[-max(5,len(generation)//4):]]
            mean = .2*mean+.8*elite.mean(0)
            sd = np.maximum(.53*sd+.47*elite.std(0),.025*s)
            candidates = (mean,elite[-1])
            scores = pool.map(reward,[(v,CHECK) for v in candidates])
            if max(scores)>best:
                best = max(scores)
                write(out/'pitched.json',dict(residual=candidates[np.argmax(scores)].tolist()))
            history.append(dict(epoch=i,train=max(returns),selection=max(scores),best=best))
            print(i,round(time.monotonic()-start,1),round(initial,3),round(best,3),flush=True)
    if best<=initial:
        raise RuntimeError('No improvement')
    write(out/'refine.json',dict(history=history,seed=args.seed,workers=args.workers,baseline=initial,
             elapsedS=time.monotonic()-start,population=args.population,
             episodes=args.rounds*(3*args.population+2*len(CHECK))+len(CHECK)))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('site',type=Path)
    p.add_argument('start',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--population',type=int,default=24)
    p.add_argument('--rounds',type=int,default=33)
    p.add_argument('--seed',type=int,default=841068)
    train(p.parse_args())
