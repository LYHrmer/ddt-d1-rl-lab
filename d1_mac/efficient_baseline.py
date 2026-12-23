"""Retime the released confidence workflow without altering its training or audit code."""
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import mujoco
import numpy as np

from . import confidence_holdout
from .d435_run import digest

PRIOR = Path(__file__).parent/'results/confidence'
WEIGHTS = PRIOR/'fit/final.npz'


def benchmark(root, jobs):
    old = json.loads((PRIOR/'holdout/summary.json').read_text())
    fit = json.loads((PRIOR/'fit/selection.json').read_text())
    if old['after_sha256'] != digest(WEIGHTS):
        raise ValueError('Unexpected prior policy')
    if jobs<1:
        raise ValueError('Positive worker count required')
    start = perf_counter()
    s = confidence_holdout.evaluate(root/'legacy',WEIGHTS,jobs)
    elapsed = perf_counter()-start
    checks = {k:digest(root/'legacy'/k)==digest(PRIOR/'holdout'/k)
              for k in ('episodes.csv','risers.csv','progress.csv','pairs.csv')}
    data = dict(train_s=fit['training_s'],train_n=fit['episodes'],train_jobs=fit['jobs'],
                audit_s=elapsed,audit_n=2*s['trials'],audit_jobs=jobs,archive_equal=checks,
                python=platform.python_version(),machine=platform.machine(),system=platform.system(),
                mujoco=mujoco.__version__,numpy=np.__version__,baseline=digest(WEIGHTS))
    (root/'baseline.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    benchmark(args.root,args.jobs)
