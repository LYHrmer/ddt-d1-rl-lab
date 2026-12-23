"""Stress-check training failures without consulting paired audit results."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shutil

from .d435_run import digest
from .mixed_eval import write_csv
from .split_select import development, evaluate, rank, read, summary
from .split_policy import save


def retry_starts(out):
    with (out/'train/sampled.csv').open(newline='') as f:
        return list(dict.fromkeys((r['band'],int(r['seed']),float(r['speed']),float(r['x']))
                                  for r in csv.DictReader(f) if not int(r['active'])))


def check(out,jobs):
    report = json.loads((out/'selection.json').read_text())
    starts = retry_starts(out)
    checked = out/'guard'
    checked.mkdir(exist_ok=True)
    # Only the highest ranked pair with complete development success participates.
    finalists = report['challenge']
    names = [k for k in finalists['ranked'] if not any(finalists['scores'][k]['safety'])][:2]
    if not names:
        names = [report['selected']]
    paths = [out/'train'/f'{k}.npz' for k in names]
    if any(digest(p)!=report['hashes'][p.stem] for p in paths):
        raise ValueError('Weights changed after selection')
    candidates = {p.stem:p for p in paths}
    if len(paths)==2:
        a,b = map(read,paths)
        for pct in (75,50,25):
            name = f'blend_{pct}'
            candidates[name] = checked/f'{name}.npz'
            save(candidates[name],(pct/100)*a+(1.-pct/100)*b)
    rows, stats, retry = [], {}, {}
    dev = [*development(),*development(True)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name,path in candidates.items():
            group = list(pool.map(evaluate,[(path,c,'retry') for c in starts]))
            retry[name] = dict(n=len(group),active=sum(r['active'] for r in group),
                               hit=sum(r['hit'] for r in group),park=sum(r['park'] for r in group))
            rows.extend(group)
            print(name, retry[name],flush=True)
        # A failed qualification never earns credit for lowering forces.
        for name,path in candidates.items():
            if retry[name]['hit']!=len(starts):
                continue
            if name in names:
                s = finalists['scores'][name]
            else:
                results = list(pool.map(evaluate,[(path,c,'development') for c in dev]))
                rows.extend(results)
                s = summary(results)
            print(name,s['safety'],s['cost'],flush=True)
            if not any(s['safety']):
                stats[name] = s
    write_csv(checked/'checks.csv',rows)
    order = rank(stats)
    best = order[0] if order else report['selected']
    shutil.copyfile(candidates[best],checked/'split.npz')
    info = dict(parents=names,hashes={k:digest(p) for k,p in candidates.items()},retry=retry,
                eligible=stats,ranked=order,selected=best,qualified=bool(order),
                sha256=digest(checked/'split.npz'))
    (checked/'guard.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('Locked',best,info['sha256'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    check(args.out,args.jobs)
