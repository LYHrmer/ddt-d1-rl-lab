"""Freeze the PPO checkpoint on paired development approaches before testing."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np

from .clear_train import BASE
from .d435_run import digest, trial
from .height_audit import cases as historical
from .mixed_eval import write_csv
from .random_select import scene
from .timing_train import stair_case

SEED = 94731


def development():
    known = dict(historical('history'))
    for i in [582, 764, 951, 1034, 1100, 1286, 1316, 1721, 1775, 1778]:
        yield ('retry', *known[i][1:])
    for speed in (.45, .80):
        for seed in (41,42,43):
            for x in (-.35,.35):
                yield 'limit', speed, 0., seed, x
    rng = np.random.default_rng(SEED)
    for i in range(90):
        v, x = stair_case(rng, (.75,.80) if i < 66 else (.45,.75))
        yield 'dev', v, 0., 41+i%3, x


def evaluate(task):
    path, (kind, v, offset, seed, x) = task
    r, steps, _ = trial(scene(offset), path, seed, v, x, 'check')
    out = dict(checkpoint=path.stem, kind=kind, speed=v, distance_m=2.+offset-x, seed=seed,
               active=r['active_pass'], parked=r['park_pass'], pitch=r['max_pitch_deg'],
               roll=r['max_roll_deg'], support=min(s['rear_support_ms'] for s in steps))
    for i in (2,3):
        for k in ('edge_mm','support_ms','command_air_ms','pre_mm'):
            out[f'rear{i}_{k}'] = steps[i-1]['rear_'+k]
    return out


def score(rows):
    fast = [r for r in rows if r['speed'] >= .75]
    info = dict(parked=sum(r['parked'] for r in rows), active=sum(r['active'] for r in rows),
                supported=sum(r['support'] >= 20 for r in rows), fast=len(fast),
                pitch95=float(np.percentile([r['pitch'] for r in fast],95)))
    for i in (2,3):
        values = [r[f'rear{i}_edge_mm'] for r in fast if r[f'rear{i}_edge_mm'] is not None]
        info[f'valid{i}'] = len(values)
        info[f'median{i}'] = float(np.median(values)) if values else None
        info[f'p05_{i}'] = float(np.percentile(values,5)) if values else None
        info[f'air05_{i}'] = float(np.percentile([r[f'rear{i}_command_air_ms'] for r in fast],5))
    return info


def rank(s, base):
    def delta(k):
        return min(s[k+str(i)]-base[k+str(i)] for i in (2,3))
    valid = min(s['valid2'],s['valid3']) == s['fast']
    lift = min(s['air05_2'],s['air05_3']) >= 36.
    value = (delta('median')+.35*delta('p05_')-.2*max(0.,s['pitch95']-base['pitch95'])
             if valid else -np.inf)
    return s['active'], s['parked'], s['supported'], valid, lift, value


def select(out, jobs):
    cfg = json.loads((out/'train/training.json').read_text())
    if cfg['base_sha256'] != digest(BASE):
        raise ValueError('Unexpected baseline')
    paths = [out/'train/initial.npz', *sorted((out/'train').glob('policy-*.npz'))]
    cases = list(development())
    candidates, records = {}, []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for path in paths:
            batch = list(pool.map(evaluate, [(path, c) for c in cases]))
            records.extend(batch)
            candidates[path.stem] = score(batch)
            print(path.stem, candidates[path.stem], flush=True)
    best = max(paths, key=lambda p:rank(candidates[p.stem], candidates['initial']))
    dst = out/'joint.npz'
    shutil.copyfile(best, dst)
    write_csv(out/'development.csv', records)
    report = dict(seed=SEED, cases=len(cases), candidates=candidates, selected=best.stem,
                  sha256=digest(dst), before_sha256=digest(BASE))
    (out/'selection.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Selected',best.stem,digest(dst))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    select(args.out, args.jobs)
