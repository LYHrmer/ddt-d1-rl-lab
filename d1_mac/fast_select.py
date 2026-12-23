"""Choose a high-speed timing checkpoint without consulting the new paired tests."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np

from .d435_run import demo_cases, digest, trial
from .mixed_eval import write_csv
from .random_select import scene
from .timing_train import margins, speed_ranges, stair_case

DEV_SEED = 76432


def development():
    yield from demo_cases(fast=True)
    yield 'slow', .45, -.17, 43, .083
    rng = np.random.default_rng(DEV_SEED)
    for i, speeds in enumerate(speed_ranges(90, True)):
        speed, x = stair_case(rng, speeds)
        yield 'dev', speed, 0., 41+i%3, x
    # Include the two speed limits for all P1 actors and both ends of the approach.
    for v in (.45, .80):
        for x in (-.35, .35):
            for seed in (41,42,43):
                yield 'limit', v, 0., seed, x


def check(task):
    path, (split, speed, offset, seed, start) = task
    result, steps, _ = trial(scene(offset), path, seed, speed, start, 'candidate')
    step = steps[1]
    return dict(checkpoint=path.stem, split=split, speed=speed, distance_m=2.+offset-start,
                seed=seed, parked=result['park_pass'], active=result['active_pass'],
                second=step['active'], rear2_mm=step['rear_pre_mm'],
                rear2_ms=step['rear_command_air_ms'], margin=min(margins(steps)),
                pitch=result['max_pitch_deg'])


def score(rows):
    """Prioritize the four demos, parking and whole flights, then the weakest lifts."""
    fast = [r for r in rows if r['speed']>=.75]
    probes = [r for r in rows if r['split'] not in ('dev','limit')]
    return dict(probes=sum(r['active'] for r in probes), parked=sum(r['parked'] for r in rows),
                active=sum(r['active'] for r in rows), fast_second=sum(r['second'] for r in fast),
                fast_active=sum(r['active'] for r in fast), fast_count=len(fast),
                tail_margin=float(np.mean(sorted(r['margin'] for r in rows)[:10])))


def rank(s):
    return s['probes']==4, s['parked'], s['active'], s['fast_second'], s['tail_margin']


def select(out, jobs):
    folder = out/'train'
    weights = [folder/'initial.npz', *sorted(folder.glob('policy-*.npz'))]
    if len(weights)<2 or not (folder/'training.json').exists():
        raise ValueError('Complete high-speed PPO training first')
    table, stats = [], {}
    cases = list(development())
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for path in weights:
            rows = list(pool.map(check, [(path, case) for case in cases]))
            table.extend(rows)
            stats[path.stem] = score(rows)
            print(path.stem, stats[path.stem], flush=True)
    best = max(weights, key=lambda path:rank(stats[path.stem]))
    write_csv(out/'development.csv', table)
    dst = out/'ppo.npz'
    shutil.copyfile(best, dst)
    report = dict(seed=DEV_SEED, cases=len(cases), candidates=stats, selected=best.stem, sha256=digest(dst))
    (out/'selection.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Selected', best.stem, report['sha256'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    select(args.out, args.jobs)
