"""Post-training sensitivity analysis on prior misses, without replacing weights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from .traction_train import HARD,score
from .traction_policy import load
from .mixed_eval import write_csv


def shortlist(dest,jobs):
    dest.mkdir(exist_ok=False,parents=True)
    t=perf_counter()
    w=load(Path(__file__).parent/'results/traction/refine/policy.json')
    pop=[]
    for j,scales in [(12,(1.,.0,.25,.5,.75,1.25)),(14,(.0,.25,.5,.75)),(13,(.0,.25,.5,.75))]:
        for scale in scales:
            p=w.copy()
            p[j]*=scale
            pop.append(p)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        log=[]
        cases=[HARD,('quad_split',44111,.60),('quad_cross',44104,.60),
               ('quad_split',43202,.52),('quad_cross',43202,.52),('quad_cross',43202,.68)]
        table=score(pool,cases,pop,0,log)
        write_csv(dest/'screen.csv',log)
        np.savez(dest/'screen.npz',options=pop)
        report=dict(candidates=table,elapsed_s=perf_counter()-t)
        (dest/'screen.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(table[:5],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=parser.parse_args()
    shortlist(args.out,args.jobs)
