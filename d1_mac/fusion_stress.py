"""Change one physical factor at a time without retraining the frozen policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from .d435_run import digest
from .fusion_audit import run,summary
from .fusion_policy import FILE
from .fusion_world import HOLDOUT,course


def trial(task):
    seed,rise,overlap=task
    result=run(seed,baseline=True,world=course(seed,rise=rise,overlap=overlap))
    return {k:v for k,v in result.items() if k not in ('risers','boxes','profile')}


def audit(path,jobs,start):
    frozen=digest(FILE)
    cases={}
    seeds=range(start,start+len(HOLDOUT))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for rise,overlap in ((.05,False),(.06,False),(.07,False),(.08,False),(.05,True)):
            rows=list(pool.map(trial,[(i,rise,overlap) for i in seeds]))
            stats=summary(rows)
            key='overlap' if overlap else f'stairs_{round(1000*rise)}'
            cases[key]=dict(rise_m=rise,overlap=overlap,summary=stats,episodes=rows)
            print(key,stats['passed'],stats['active_pass'],stats['collisions'],stats['falls'],flush=True)
    if digest(FILE)!=frozen:
        raise ValueError('Fusion weights changed during the stress test')
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(dict(policy_sha256=frozen,cases=cases),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=4)
    p.add_argument('--start',type=int,default=28831)
    args=p.parse_args()
    audit(args.path,args.jobs,args.start)
