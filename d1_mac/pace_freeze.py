"""Recheck controllers on failed training starts and freeze before the paired test."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from .pace_select import development, evaluate, rank, summarize
from .pace_train import digest, save, write_csv


def challenge(path):
    # Remove duplicate mirrored runs. A branch is never a new initial approach.
    with path.open(newline='') as f:
        return list(dict.fromkeys((int(r['seed']),float(r['speed']),2.-float(r['distance_m']))
                                  for r in csv.DictReader(f)
                                  if r['active']=='0' and r['source']=='0'))


def freeze(out,jobs):
    folder = out/'finalists'
    folder.mkdir(exist_ok=True)
    paths = []
    for root in (out,out/'refine'):
        report = json.loads((root/'selection.json').read_text())
        path = root/'train'/(report['selected']+'.npz')
        if digest(path)!=report['sha256']:
            raise ValueError('Checkpoint changed after development')
        paths.append(path)
    # Check the two stage winners and shrinkage towards earlier learned policies.
    # There is only one fixed matrix at inference for every speed and every stair.
    with np.load(paths[0]) as f, np.load(paths[1]) as g:
        a,b = f['pace'],g['pace']
    candidates = dict(first=a, refined=b, average=.5*(a+b), conservative=.8*b, small=.6*b)
    # Also test damping the lowest-cost precision checkpoint with >=95% active
    # starts. It must still compete on the same full, strict acceptance criteria.
    eligible = {k:s for k,s in report['candidates'].items()
                if s['active']>=.95*report['cases'] and s['cost'] is not None}
    tracking = min(eligible,key=lambda k:eligible[k]['cost']) if eligible else None
    if tracking and tracking!=report['selected']:
        with np.load(out/'refine/train'/(tracking+'.npz')) as g:
            candidates.update(track80=.8*g['pace'], track60=.6*g['pace'])
    cases = list(development())
    hard = challenge(out/'train/sampled.csv')
    rows, stats = [], {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name, w in candidates.items():
            path = folder/(name+'.npz')
            save(path, w)
            batch = list(pool.map(evaluate,[(path,k) for k in cases+hard]))
            for i,r in enumerate(batch):
                r['group'] = 'development' if i<len(cases) else 'training_retry'
            stats[name] = summarize(batch) | dict(
                retry_active=sum(r['active'] for r in batch[len(cases):]),sha256=digest(path))
            rows.extend(batch)
            print(name,stats[name],flush=True)
    best = max(candidates,key=lambda name:rank(stats[name]))
    dest = out/'pace.npz'
    shutil.copyfile(folder/(best+'.npz'), dest)
    write_csv(out/'finalists.csv',rows)
    report = dict(tracking=tracking, development=len(cases), training_retry=len(hard), candidates=stats,
                  selected=best,sha256=digest(dest))
    (out/'freeze.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Frozen',best,report['sha256'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=6)
    args = p.parse_args()
    freeze(args.out,args.jobs)
