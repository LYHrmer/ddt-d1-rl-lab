"""Refit only the continuous speed coefficient, using a common panel of approaches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from .d435_run import digest
from .fast_audit import BASELINE
from .fast_select import check, score
from .mixed_eval import write_csv
from .timing_train import speed_ranges, stair_case

SEED = 76482


def panel(failures):
    # Reclassify the first test as diagnostic once we use it to choose a gain.
    seen = set()
    with failures.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['case'] in seen:
                continue
            seen.add(row['case'])
            yield 'retry',float(row['speed']),float(row['offset']),int(row['seed']),float(row['start'])
    rng = np.random.default_rng(SEED)
    for i, bounds in enumerate(speed_ranges(100,True)):
        v, x = stair_case(rng,bounds)
        yield 'dev',v,0.,41+i%3,x


def fit(out, jobs):
    report = json.loads((out/'timing-stage/summary.json').read_text())
    if report['before_sha256']!=digest(BASELINE) or report['after_sha256']!=digest(out/'ppo.npz'):
        raise ValueError('Expected the first paired audit for these weights')
    with np.load(out/'ppo.npz',allow_pickle=False) as data:
        source = dict(data)
    paths = []
    folder = out/'slopes'
    folder.mkdir(exist_ok=True)
    # Search around the previous slope. Score adjacent candidates as well so
    # a single unusually good parameter value cannot win on its own.
    grid = source['rear_calf_slope'].item()+.05*np.arange(-6,3)
    for i,slope in enumerate(grid):
        path = folder/f'slope-{i}.npz'
        np.savez(path,**(source | dict(rear_calf_slope=slope)))
        paths.append(path)
    cases = list(panel(out/'timing-stage/failures.csv'))
    table, summary = [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for path,slope in zip(paths,grid):
            rows = list(pool.map(check,[(path,c) for c in cases]))
            table.extend(rows)
            stats = score(rows)
            stats['recovered'] = stats.pop('probes')
            stats.update(slope=float(slope), checkpoint=path.stem)
            summary.append(stats)
            print(path.stem,stats,flush=True)
    def rank(i):
        c = summary[i]
        window = summary[i-1:i+2]
        return (c['parked'],c['active'],sum(r['active'] for r in window),
                min(r['tail_margin'] for r in window),c['tail_margin'])
    # Outer grid points are controls for perturbation only.
    best = max(range(1,len(paths)-1),key=rank)
    dest = out/'timing.npz'
    shutil.copyfile(paths[best],dest)
    write_csv(out/'gain_development.csv',table)
    result = dict(seed=SEED,cases=len(cases),ppo_sha256=digest(out/'ppo.npz'),candidates=summary,
                  selected=paths[best].stem,sha256=digest(dest))
    (out/'gain.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['selected'],result['sha256'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=6)
    a = p.parse_args()
    fit(a.out,a.jobs)
