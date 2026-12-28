"""Two marginal action advantages and training-only contrast neighbourhoods."""
from pathlib import Path
import argparse
import json
from .split_value_samples import batch
from .grip_split_value import HEADS
import numpy as np

SEED=429530
GAP=.10


def scores(m):
    # Vehicle pitch and pitch rate vs longitudinal progress. Termination is
    # deliberately shared so a premature fall cannot shorten either objective.
    cost=6.*m['failed']
    return np.array([-m['tilt']/.17-.50*m['rate']/1.8-.25*m['peak']/.30-cost,
                     -m['rmse']/.16-.50*abs(m['debt'])/.04-m['reverse']/.016-cost])


def effects(row):
    a,p,d,both=(scores(m) for m in row['arms'])
    legs=.5*((p-a)+(both-d))
    wheels=.5*((d-a)+(both-p))
    return np.array([legs[0],wheels[1]]),both-p-d+a


def read(work,split):
    return json.loads((work/(split+'.json')).read_text())


def neighbours(rows):
    # Rank whole training runs by each channel and direction, taking at most
    # one parent per group across all four queues. No validation/test queries.
    queues={}
    for head in range(2):
        for sign in (-1,1):
            ranked=[]
            for i,r in enumerate(rows):
                if not r['rows']:continue
                gap,tick=max((sign*effects(s)[0][head],s['tick']) for s in r['rows'])
                if gap>=GAP:ranked.append((float(gap),tick,i))
            queues[head,sign]=sorted(ranked)
    rng=np.random.default_rng(SEED)
    used=set()
    trials=[]
    for _ in range(16):
        for (j,sign),queue in queues.items():
            while queue and queue[-1][2] in used:queue.pop()
            if not queue:continue
            gap,tick,i=queue.pop()
            used.add(i)
            c=rows[i]['case']
            for k in range(2):
                # Keep both sides of the reference, changing timing and physics.
                sign_dt=1 if k else -1
                d=c['domain'].copy()
                d['mu']=max(.34,d['mu']+rng.uniform(-.012,.012))
                if 'low' in d:d['low']+=rng.uniform(-.008,.008)
                scale=rng.uniform(.98,1.02)
                d['mass']*=scale
                d['inertia']*=scale
                trials.append(dict(c,name=f"near-{c['name']}-{k}",parent=c['name'],
                    source_tick=tick,channel=HEADS[j],direction=sign,gap=gap,domain=d,
                    start=c['start']+rng.uniform(-.009,.009),end=c['end']+rng.uniform(-.008,.008),
                    onset_s=c['onset_s']+sign_dt*rng.uniform(.012,.055),
                    duration_s=c['duration_s']+rng.uniform(-.05,.05)))
    return trials


def counterexamples(rows):
    """Resample the under-represented negative drive direction on training routes only."""
    rng=np.random.default_rng(SEED+1)
    trials=[]
    for r in rows:
        if not r['rows']:continue
        gap,tick=min((float(effects(s)[0][1]),s['tick']) for s in r['rows'])
        if gap>-GAP:continue
        c=r['case']
        for k in range(6):
            d=c['domain'].copy()
            d['mu']+=rng.uniform(-.006,.006)
            if 'low' in d:d['low']+=rng.uniform(-.005,.005)
            d['damping']*=rng.uniform(.98,1.02)
            trials.append(dict(c,name=f"counter-{c['name']}-{k}",parent=c['name'],
                 source_tick=tick,channel='drive',direction=-1,gap=-gap,domain=d,
                 start=c['start']+rng.uniform(-.005,.005),end=c['end']+rng.uniform(-.005,.005),
                 onset_s=c['onset_s']+rng.uniform(-.025,.025),
                 duration_s=c['duration_s']+rng.uniform(-.03,.03)))
    return trials


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--counter',action='store_true')
    args=p.parse_args()
    jobs=(counterexamples([r for k in ('archive','extra','near') for r in read(args.work,k)])
          if args.counter else neighbours(read(args.work,'archive')))
    print('Extra contrast cases',len(jobs),flush=True)
    batch(args.work,'counter' if args.counter else 'near',jobs,args.workers)
