"""Choose a single controller using independent starts before the paired audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np

from .pace_run import run_episode
from .pace_train import digest, stair_case, write_csv

SEED = 119561


def development():
    rng = np.random.default_rng(SEED)
    for n, low, high in [(54,.75,.80),(27,.55,.75),(27,.45,.55)]:
        for i in range(n):
            v, x = stair_case(rng,(low,high))
            yield 41+i%3, v, x


def evaluate(task):
    path, (seed, v, x) = task
    row, steps, _ = run_episode(path,seed,v,x)
    a, b = (sum(s[axle+'_impulse_ns'] for s in steps) for axle in ('front','rear'))
    speed = row['traverse_mps']
    return dict(name=path.stem, seed=seed, speed=v, distance_m=2.-x,
                active=row['active_pass'], parked=row['park_pass'], pitch=row['max_pitch_deg'],
                min_support=min(s[ax+'_support_ms'] for s in steps for ax in ('front','rear')),
                front=a,rear=b,total=a+b,actual=speed,rmse=row['traverse_rmse_mps'],
                within=int(speed is not None and abs(speed/v-1.)<=.10),
                track_error=abs(speed-v) if speed is not None else None)


def summarize(rows):
    def avg(key, group):
        values = [r[key] for r in group if r['active'] and r[key] is not None]
        return round(float(np.mean(values)),5) if values else None
    fast = [r for r in rows if r['speed']>=.75]
    s = dict(active=sum(r['active'] for r in rows), parked=sum(r['parked'] for r in rows),
             support=sum(r['min_support']>=20 for r in rows),
             within=sum(r['within'] for r in rows), fast_within=sum(r['within'] for r in fast))
    for key in ('total','front','rear','actual','track_error','rmse','pitch'):
        s[key] = avg(key, rows)
        s['fast_'+key] = avg(key, fast)
    if s['active']:
        s['cost'] = round(s['total']/200. + s['rmse']/.16 + s['track_error']/.09
                          + (.5-s['fast_within']/len(fast)*.5),5)
    else:
        s['cost'] = None
    return s


def rank(s):
    return (s['active'],s['parked'],s['support'], -(s['cost'] if s['cost'] is not None else 1.e6))


def select(out,jobs):
    folder = out/'train'
    candidates = [folder/'initial.npz', *sorted(folder.glob('policy-*.npz'))]
    if len(candidates)<2 or not (folder/'training.json').is_file():
        raise ValueError('Finish training before selecting a policy')
    stats, rows = {}, []
    cases = list(development())
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for path in candidates:
            batch = list(pool.map(evaluate, [(path, case) for case in cases]))
            stats[path.stem] = summarize(batch)
            rows.extend(batch)
            print(path.stem, stats[path.stem], flush=True)
    write_csv(out/'development.csv', rows)
    best = max(candidates,key=lambda p:rank(stats[p.stem]))
    dest = out/'pace.npz'
    shutil.copyfile(best, dest)
    result = dict(seed=SEED, cases=len(cases), candidates=stats, selected=best.stem, sha256=digest(dest))
    (out/'selection.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Selected', best.stem, result['sha256'], flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=6)
    args = p.parse_args()
    select(args.out,args.jobs)
