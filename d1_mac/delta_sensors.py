"""Extra actuator-response traces and a disjoint scale calibration set."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from .delta_cases import cases, prior_signatures, save
from .delta_samples import Trial, STAGES, ACTIONS, NEUTRAL
from .chain_samples import rollout


def trace(job):
    c,coast=job
    g=Trial()
    g.coast=coast
    s=rollout(c,g)
    rows=[]
    for r in s['rows']:
        act=ACTIONS[r['action']]
        if r['complete']:
            obs=(*r['obs'],*act,r['value'],r['predicted'])
            rows.append([obs,NEUTRAL if coast else act,r['front_target']])
    return dict(name=c['name'],coast=coast,rows=rows)


def inputs():
    for stage in STAGES+('calibration',):
        for i,c in enumerate(cases(stage)):
            # Include additional on-policy windows outside the states forked
            # for return estimation. Calibration has no critic targets.
            yield c,bool(i%2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    sig=prior_signatures()
    with ProcessPoolExecutor(a.workers) as pool:
        rows=[]
        for i,d in enumerate(pool.map(trace,inputs()),1):
            rows.append(d)
            if i%32==0:
                print(d['name'],i,flush=True)
    if sig!=prior_signatures():
        raise ValueError('Parent changed')
    save(a.work/'sensors.json',dict(weights=sig,rows=rows))
    print(len(rows),sum(len(r['rows']) for r in rows),'complete')
