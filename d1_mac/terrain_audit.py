"""Run full matched trials against the actual previous Mac checkpoint."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from . import curriculum_audit as audit, curriculum_atec
from .d435_run import digest
from .terrain_policy import BASELINE

REFERENCE = '22dc743d5059e7d2861b32d22aea53a2bffb95625b92ebe11d7861ca5368cc18'
SEEDS = (264611,264621)


def suites():
    # Older fixed scenarios and historical regressions are separate from the
    # independent final evaluation, with 24 paired approaches per route.
    return {'terrain': (audit.terrain.SEED,audit.terrain.cases),
            'standard': (None,audit.standard),
            'stress': (audit.stress.SEED,audit.stress.cases),
            'confirm': (audit.CONFIRM,partial(audit.fresh,audit.CONFIRM)),
            'fresh': (audit.SEED,audit.fresh),
            **{f'unseen{i+1}':(seed,partial(audit.fresh,seed)) for i,seed in enumerate(SEEDS)}}


def evaluate(out,weights,jobs=8,groups=None):
    if not 1<=jobs<=8:
        raise ValueError('Use 1 to 8 workers')
    if digest(BASELINE)!=REFERENCE:
        raise ValueError('Previous D1-Curriculum weights have changed')
    test = partial(audit.pair,baseline=BASELINE)
    common = dict(before_sha256=REFERENCE,after_sha256=digest(weights),jobs=jobs,
                  numpy=np.__version__,mujoco=mj.__version__)
    out.mkdir(parents=True,exist_ok=True)
    start = perf_counter()
    counts = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name,(seed,design) in suites().items():
            if groups and name not in groups:
                continue
            specs = sorted(design(),key=lambda s:s['case'])
            counts[name] = len(specs)
            if len({s['case'] for s in specs})!=len(specs):
                raise ValueError('Duplicate case')
            tasks = sorted(specs,key=lambda s:-s.get('drive_m',5.)/s['speed'])
            t = perf_counter()
            results = {}
            for spec,result in zip(tasks,pool.map(test,((weights,m) for m in tasks)),strict=True):
                results[spec['case']] = result
                if len(results)%40==0:
                    print(name,len(results),'/',len(tasks),round(perf_counter()-t,1),flush=True)
            if digest(weights)!=common['after_sha256'] or digest(BASELINE)!=REFERENCE:
                raise ValueError('Checkpoint changed')
            audit.save(out/name,name,specs,results,dict(**common,seed=seed,trials=len(specs),
                       episodes=2*len(specs),elapsed_s=perf_counter()-t))
    if not groups or 'atec' in groups:
        curriculum_atec.evaluate(out/'atec',weights,jobs,baseline=BASELINE)
        counts['atec'] = len(list(curriculum_atec.cases()))
    report = dict(**common,counts=counts,trials=sum(counts.values()),simulations=2*sum(counts.values()),
                  elapsed_s=perf_counter()-start)
    if not groups:
        (out/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--groups',nargs='+',choices=(*suites(),'atec'))
    args = p.parse_args()
    evaluate(args.out,args.weights,args.jobs,args.groups)
