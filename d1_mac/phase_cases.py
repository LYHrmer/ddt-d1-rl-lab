"""Paired ramps for contact-aware recovery. Fit only on prior releases."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import numpy as np

from .grip_margin import Margin
from .margin_cases import measure
from .reserve_cases import fresh

ROOT=Path(__file__).parent/'results/stair_phase'
SEED=4813005


def history():
    for f in ('archive','blind','replication'):
        for r in json.loads((ROOT.parent/'stair_margin'/(f+'.json')).read_text())['rows']:
            yield dict(**{k:v for k,v in r.items() if k not in ('mode','previous','current')},
                       previous=r['current'],default=r['previous'])


def independent():
    for c in fresh(SEED,n=192):
        yield dict(c,batch='validation')


def wheel(c):
    data,agent=measure(c,Margin,omit='legs')
    return dict(c,wheel=data),np.asarray(agent.audit_trace)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    cases=list(history())
    # Replay the last failed runs first. Previous results and IDs are never inputs to the actor.
    ids=sorted(range(len(cases)),key=lambda i:(cases[i]['previous']['passed'],not cases[i]['default']['passed']))
    rows=[None]*len(ids)
    with ProcessPoolExecutor(a.workers) as pool:
        for n,(i,(c,x)) in enumerate(zip(ids,pool.map(wheel,[cases[i] for i in ids]),strict=True)):
            rows[i]=c
            np.save(a.work/f'wheel-{i}.npy',x)
            if n%64==63 or n==26:print('wheel',n+1,flush=True)
    (a.work/'wheel.json').write_text(json.dumps(rows,allow_nan=False))
    print('Finished',sum(x['wheel']['passed'] for x in rows),flush=True)

if __name__=='__main__':main()
