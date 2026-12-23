"""Compare rear lift on the same approaches, prioritizing stable whole flights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from .d435_run import digest, trial
from .mixed_eval import write_csv
from .random_select import scene
from .timing_train import speed_ranges, stair_case

BASE = Path(__file__).parent/'results/fast'
SEED = 83521


def development():
    # Include previous misses, not the representative #1710 replay.
    seen = set()
    for path in (BASE/'failures.csv', BASE/'timing-stage/failures.csv'):
        with path.open(newline='') as f:
            for r in csv.DictReader(f):
                if r['case'] not in seen:
                    seen.add(r['case'])
                    yield 'retry', float(r['speed']), float(r['offset']), int(r['seed']), float(r['start'])
    for v, offset in [(.6, -.17), (.6, .19), (.45, -.17)]:
        yield 'demo', v, offset, 43, .083
    for v in (.45, .8):
        for x in (-.35, .35):
            for seed in (41, 42, 43):
                yield 'limit', v, 0., seed, x
    rng = np.random.default_rng(SEED)
    for i, bounds in enumerate(speed_ranges(60, True)):
        v, x = stair_case(rng, bounds)
        yield 'random', v, 0., 41+i%3, x
    # Prior high-speed misses were concentrated on actor 42.
    for _ in range(18):
        v, x = stair_case(rng, (.75, .8))
        yield 'stress', v, 0., 42, x


def evaluate(job):
    weights, (group, speed, offset, seed, x) = job
    result, steps, _ = trial(scene(offset), weights, seed, speed, x, 'candidate')
    row = dict(checkpoint=weights.stem, group=group, speed=speed, offset=offset, start=x,
               distance_m=2.+offset-x, seed=seed, parked=result['park_pass'],
               active=result['active_pass'], pitch=result['max_pitch_deg'])
    for i in (2, 3):
        row[f'rear{i}_pre_mm'] = steps[i-1]['rear_pre_mm']
        row[f'rear{i}_ms'] = steps[i-1]['rear_command_air_ms']
    return row


def score(rows):
    fast = [r for r in rows if r['speed'] >= .75]
    stats = dict(parked=sum(r['parked'] for r in rows), active=sum(r['active'] for r in rows),
                 fast=len(fast), max_pitch=max(r['pitch'] for r in rows))
    for i in (2, 3):
        heights = [r[f'rear{i}_pre_mm'] for r in fast]
        stats[f'median{i}'] = float(np.median(heights))
        stats[f'p05_{i}'] = float(np.percentile(heights, 5))
        stats[f'min_ms{i}'] = min(r[f'rear{i}_ms'] for r in fast)
    return stats


def rank(stats, baseline):
    # Reward improvement on the weaker of the two steps, including the lower tail.
    def gain(measure):
        return min(stats[measure+str(i)]-baseline[measure+str(i)] for i in (2, 3))
    return stats['parked'], stats['active'], gain('median')+.35*gain('p05_')


def assess(pool, cases, paths, table, stats):
    for path in paths:
        rows = list(pool.map(evaluate, [(path, c) for c in cases]))
        table.extend(rows)
        stats[path.stem] = score(rows)
        print(path.stem, stats[path.stem], flush=True)


def select(out, jobs):
    folder = out/'train'
    initial = folder/'initial.npz'
    training = json.loads((folder/'training.json').read_text())
    if 'height_reward' not in training or training['randomized_from_sha256'] != digest(BASE/'timing.npz'):
        raise ValueError('Expected a height fine-tune from the published fast policy')
    cases = list(development())
    paths = [initial, *sorted(folder.glob('policy-*.npz'))]
    stats, table = {}, []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        assess(pool, cases, paths, table, stats)
    chosen = max(paths, key=lambda p: rank(stats[p.stem], stats['initial']))
    write_csv(out/'development.csv', table)
    dest = out/'ppo.npz'
    shutil.copyfile(chosen, dest)
    report = dict(seed=SEED, cases=len(cases), candidates=stats, selected=chosen.stem, sha256=digest(dest))
    (out/'selection.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('Selected', chosen.stem, report['sha256'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--jobs', type=int, default=6)
    args = p.parse_args()
    select(args.out, args.jobs)
