"""From-rest independent reference rollouts. Outputs are not available to policy search."""
import argparse
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
from .grip_axle import Axle
from .grip_margin import Margin
from .phase_cases import independent,measure


def reference(c):
    default,_=measure(c,Axle)
    previous,_=measure(c,Margin)
    wheel,_=measure(c,Margin,omit='legs')
    return dict(c,default=default,previous=previous,wheel=wheel)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    rows=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(reference,independent()):
            rows.append(row)
            if len(rows)%32==0:print('reference',len(rows),flush=True)
    (args.work/'reference.json').write_text(json.dumps(rows,allow_nan=False))
