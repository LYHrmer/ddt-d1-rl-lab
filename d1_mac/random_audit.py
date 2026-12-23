"""Paired D435 four-riser audit. Run the holdout only after freezing the checkpoint."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .d435 import NEW
from .d435_run import digest, tests, trial
from .mixed import course
from .mixed_eval import write_csv

HOLDOUT_SEED = 74013
CONSTANT_SEED = 80537
CONFIRM_SEED = 88322
METRICS = ('park_pass', 'active_pass', 'third_active', 'third_rear_active')


def random_cases(seed, count, label):
    rng = np.random.default_rng(seed)
    for i in range(count):
        distance = float(rng.uniform(1.65, 2.35))
        speed = float(rng.uniform(.45, .80))
        yield label, speed, 0., 41+i%3, 2.-distance


def cases(confirm=False):
    yield from tests()
    # The first 180 cases were used to diagnose loss of rear support. After
    # fitting the amplitude they can only be counted as regression tests.
    yield from random_cases(HOLDOUT_SEED, 180, 'diagnostic' if confirm else 'holdout')
    if confirm:
        # The next 300 exposed speed-dependent failures with constant amplitude.
        yield from random_cases(CONSTANT_SEED, 300, 'speed_check')
        yield from random_cases(CONFIRM_SEED, 450, 'holdout')


@lru_cache(maxsize=3)
def scene(offset):
    return course('stairs', offset=offset, d435=True)


def paired(job):
    index, (source, speed, offset, seed, x), weights = job
    split = 'regression' if source in ('published','random') else source
    case = dict(case=index, split=split, source=source, speed=speed, distance_m=2.+offset-x,
                offset=offset, start=x, seed=seed)
    episodes, risers = [], []
    for mode, path in [('before', NEW), ('after', weights)]:
        result, steps, _ = trial(scene(offset), path, seed, speed, x, mode)
        third = steps[2]
        row = {**case, **result, 'mode': mode}
        row.update(third_active=third['active'], third_rear_active=third['rear_active'],
                   rear3_pre_mm=third['rear_pre_mm'],
                   rear3_command_air_ms=third['rear_command_air_ms'],
                   missed_steps=' '.join(str(r['step']) for r in steps if not r['active']))
        episodes.append(row)
        risers.extend({**case, 'mode': mode, **r} for r in steps)
    pair = dict(case)
    for row in episodes:
        for key in (*METRICS, 'steps_active', 'rear3_pre_mm', 'rear3_command_air_ms'):
            pair[row['mode']+'_'+key] = row[key]
    return pair, episodes, risers


def summarize(pairs):
    """Count gains and losses within pairs. Each denominator includes all attempts."""
    result = dict(trials=len(pairs))
    for mode in ('before', 'after'):
        result[mode] = {k: sum(p[mode+'_'+k] for p in pairs) for k in (*METRICS, 'steps_active')}
    for key in METRICS:
        changes = [p['after_'+key]-p['before_'+key] for p in pairs]
        result[key] = dict(gained=changes.count(1), lost=changes.count(-1))
    return result


def audit(out, weights, jobs, *, confirm=False):
    out.mkdir(parents=True, exist_ok=True)
    hashes = digest(NEW), digest(weights)
    suite = list(cases(confirm))
    pairs, episodes, risers = [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = ((i, case, weights) for i, case in enumerate(suite, 1))
        for pair, rows, steps in pool.map(paired, tasks):
            pairs.append(pair)
            episodes.extend(rows)
            risers.extend(steps)
            if len(pairs)%30 == 0:
                print(f'{len(pairs)}/{len(suite)} pairs', flush=True)
    if hashes != (digest(NEW), digest(weights)):
        raise RuntimeError('Timing weights changed during the paired audit')

    write_csv(out/'pairs.csv', pairs)
    write_csv(out/'episodes.csv', episodes)
    write_csv(out/'risers.csv', risers)
    with (out/'failures.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(row for row in episodes if not row['active_pass'])

    stats = dict(before_sha256=hashes[0], after_sha256=hashes[1],
                 holdout_seed=CONFIRM_SEED if confirm else HOLDOUT_SEED,
                 mujoco=mj.__version__, numpy=np.__version__)
    if confirm:
        stats['diagnostic_seed'] = HOLDOUT_SEED
        stats['speed_check_seed'] = CONSTANT_SEED
    for split in dict.fromkeys(p['split'] for p in pairs):
        subset = [p for p in pairs if p['split'] == split]
        stats[split] = summarize(subset)
        print(split, stats[split], flush=True)
    stats['by_speed'] = {}
    for low, high in ((.45, .55), (.55, .65), (.65, .75), (.75, .80)):
        group = [p for p in pairs if p['split'] == 'holdout' and low <= p['speed'] < high]
        stats['by_speed'][f'[{low:.2f},{high:.2f})'] = summarize(group)
    (out/'summary.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=5)
    parser.add_argument('--confirm', action='store_true', help='Reserve 450 fresh cases after amplitude fitting')
    args = parser.parse_args()
    audit(args.out, args.weights, args.jobs, confirm=args.confirm)
