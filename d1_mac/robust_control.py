"""Additional paired control: new perception with previous action weights, no fitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .d435_run import digest
from .mixed_eval import write_csv
from .robust_audit import cases, measure, BASELINE
from .robust_train import base, save

SUITES = ('grid','jitter','clean','sensor','terrain','combined')
METRICS = ('active_pass','park_pass','active_traverse_within_10pct','active_traverse_within_5pct',
           'rear_upward_impulse_ns','front_upward_impulse_ns','abs_bias_pct','stalled','most_edges',
           'dropped_frames','traverse_mps','rear2_edge_mm','rear3_edge_mm')


def run(task):
    path,meta = task
    r,_,_ = measure((path,'control',meta))
    return dict(**meta,**{key:r[key] for key in METRICS})


def control(out,jobs):
    out.mkdir(parents=True,exist_ok=True)
    path = out/'perception.npz'
    save(path,base())
    with np.load(BASELINE,allow_pickle=False) as f, np.load(path,allow_pickle=False) as p:
        for key in f.files:
            np.testing.assert_array_equal(f[key],p[key])
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(run,[(path,m) for s in SUITES for m in cases(s)]))
    report = dict(baseline_sha256=digest(BASELINE),perception_sha256=digest(path))
    for suite in SUITES:
        group = [r for r in rows if r['suite']==suite]
        g = report[suite] = {k:sum(r[k] for r in group) for k in (*METRICS[:4],'stalled')}
        g['n'] = len(group)
        for k in METRICS[4:7]:
            v = [r[k] for r in group if r['active_pass']]
            g[k] = float(np.mean(v)) if v else None
        print(suite, g['active_pass'], g['active_traverse_within_10pct'], g['rear_upward_impulse_ns'],flush=True)
    write_csv(out/'perception.csv',rows)
    (out/'perception.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=8)
    args = parser.parse_args()
    control(args.out,args.jobs)
