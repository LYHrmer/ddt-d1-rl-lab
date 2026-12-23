"""Calibrate attenuation on intermediate short treads before the independent test."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np

from .confidence_audit import get_case
from .confidence_policy import save
from .confidence_train import rollout, spec
from .d435_run import digest
from .mixed_eval import write_csv

# All of these trials are development/regression data, including the first scan.
IDS = (6350,6300,6083,6082,6419,6420,6422,6074,6091,6343)
FACTORS = (0.,.6,.9,1.)


def examples():
    for n in IDS:
        group = 'old_combined' if n<6264 else 'prior_combined' if n<6410 else 'combined'
        yield spec(get_case(group,n),str(n))


def rank(rows):
    passed = [r for r in rows if r['hit']]
    return [sum(not r['hit'] for r in rows[:4]),sum(not r['park'] for r in rows),
            len(rows)-len(passed),sum(abs(r['bias'])>5. for r in passed),
            -sum(r['reward'] for r in rows)]


def calibrate(root,jobs):
    fit = json.loads((root/'selection.json').read_text())
    source = root/(fit['selected']+'.npz')
    if digest(source)!=fit['sha256']:
        raise ValueError('Selected checkpoint changed')
    with np.load(source,allow_pickle=False) as f:
        w = f['confidence']
    logs,ranks = [],{}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for factor in FACTORS:
            name = 'factor-%03d' % round(100*factor)
            path = root/(name+'.npz')
            save(path,w,continuation=factor)
            rows = list(pool.map(rollout,[(path,name,None,0,s) for s in examples()]))
            ranks[name] = rank(rows)
            logs.extend(rows)
    selected = min(ranks,key=ranks.get)
    shutil.copyfile(root/(selected+'.npz'),root/'final.npz')
    result = dict(selected=selected,ranks=ranks,calibration_ids=IDS,
                  source_sha256=digest(source),sha256=digest(root/'final.npz'))
    write_csv(root/'calibration.csv',logs)
    (root/'calibration.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    calibrate(args.root,args.jobs)
