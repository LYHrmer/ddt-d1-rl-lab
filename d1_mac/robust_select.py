"""Fit a shared wheel bias and speed gain on development rollouts only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import numpy as np

from .d435_run import digest
from .mixed_eval import write_csv
from .robust_train import rollout, validation

TRIMS = ((0.,0.),(-.020,0.),(-.035,0.),(-.025,-.026),(-.035,-.035),(-.045,-.040))


def rank(rows):
    dev = [r for r in rows if r['group']=='dev']
    regular = [r for r in rows if r['scenario']=='clean']
    misses = sum(not r['hit'] for r in regular)
    cost = [r['rear']+.14*r['front']+5.*abs(r['bias'])+40.*r['std']+
            .5*r['pitch'] if r['hit'] else 95. for r in dev]
    return [misses,sum(not r['active'] for r in rows),
            sum(not r['hit'] for r in dev),sum(not r['hit'] or abs(r['bias'])>5. for r in rows),
            float(np.mean(cost))]


def select(root,jobs):
    spec = list(validation())
    src = root/'robust.npz'
    ref = json.loads((root/'selection.json').read_text())
    if ref['sha256']!=digest(src):
        raise ValueError('Selected policy changed')
    results,ranks,params = [],{},{}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i,(bias,gain) in enumerate(TRIMS):
            p = root/f'wheel-{i:02}.npz'
            if i:
                with np.load(src,allow_pickle=False) as f:
                    data = dict(f)
                data['drive'][:,:2] += [bias,gain]
                np.savez(p,**data)
            else:
                shutil.copyfile(src,p)
            rows = list(pool.map(rollout,[(p,p.stem,None,0,s) for s in spec]))
            results.extend(rows)
            params[p.stem] = (bias,gain)
            ranks[p.stem] = rank(rows)
            print(p.stem, ranks[p.stem],flush=True)
            write_csv(root/'wheel.csv',results)
    best = min(ranks,key=ranks.get)
    target = root/'final.npz'
    shutil.copyfile(root/(best+'.npz'),target)
    summary = dict(selected=best,initial_sha256=ref['sha256'],sha256=digest(target),
                   development_cases=len(spec),parameters=params,ranks=ranks)
    (root/'wheel.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(best,summary['sha256'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--jobs',type=int,default=8)
    args = parser.parse_args()
    select(args.root,args.jobs)
