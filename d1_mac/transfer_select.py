"""Calibrate only the high-speed leg basis on a fresh development stratum."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np

from .d435_run import digest
from .mixed_eval import write_csv
from .transfer_policy import save
from .transfer_train import rollout, SEED

# Changes to preparation, swing knee and swing hip in milliradians.
PROBES = ((0,0,0),(3,0,0),(4,-2,-1),(6,0,0),(2,-2,-3),(5,-2,-3))


def development():
    rng = np.random.default_rng(SEED+2)
    for mode,n in [('clean',24),('sensor',12),('terrain',6),('combined',6),('depth',6)]:
        lo,hi = (.66,.75) if mode=='depth' else (.75,.80)
        for i in range(n):
            v = lo+(hi-lo)*(i+rng.random())/n
            j = int(rng.integers(10**7,10**9))
            yield 'fast',mode,41+i%3,v,rng.uniform(-.35,.35),j,j


def rank(rows):
    nominal = [r for r in rows if r['scenario'] in ('clean','sensor')]
    hit = [r for r in nominal if r['hit']]
    miss = lambda group:sum(not r['hit'] for r in group)
    def avg(key):
        return float(np.mean([r[key] for r in hit])) if hit else 0.
    shortfall = max(0.,26.-avg('edge2'))+max(0.,20.-avg('edge3'))
    cost = sum((1.5*abs(r['bias'])+r['rear']+.12*r['front']+25.*r['std']+.4*r['pitch']
                if r['hit'] else 100.) for r in rows)/len(rows)
    return [miss(nominal),sum(r['up2']>0. or r['up3']>0. for r in hit),
            int(shortfall>2.),miss(rows),sum(abs(r['bias'])>5. for r in hit),float(cost+1.8*shortfall)]


def calibrate(root,jobs):
    src = root/'selected.npz'
    fit = json.loads((root/'selection.json').read_text())
    if fit['sha256']!=digest(src):
        raise ValueError('Training selection changed')
    with np.load(src,allow_pickle=False) as f:
        w = f['transfer']
    dev = list(development())
    results,ranks,probes = [],{},{}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i,probe in enumerate(PROBES):
            p = root/f'fast-{i:02}.npz'
            candidate = w.copy()
            candidate[48:51] += .001*np.array(probe)
            save(p,candidate)
            rows = list(pool.map(rollout,[(p,p.stem,None,0,s) for s in dev]))
            results.extend(rows)
            probes[p.stem] = probe
            ranks[p.stem] = rank(rows)
            write_csv(root/'fast.csv',results)
            print(p.stem,ranks[p.stem],flush=True)
    chosen = min(ranks,key=ranks.get)
    target = root/'final.npz'
    shutil.copyfile(root/(chosen+'.npz'),target)
    summary = dict(seed=SEED+2,dev_cases=len(dev),selected=chosen,
                   initial_sha256=fit['sha256'],sha256=digest(target),offsets_mrad=probes,ranks=ranks)
    (root/'fast.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('frozen',chosen,summary['sha256'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    calibrate(args.root,args.jobs)
