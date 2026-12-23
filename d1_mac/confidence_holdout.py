"""Final independent comparison on 96 new approaches with five matched disturbances."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import confidence_audit as audit, robust_audit as robust
from .d435_run import digest
from .mixed_eval import write_csv

SEED, FIRST = 261826, 6556
SCENARIOS = audit.SCENARIOS


def cases(suite=None):
    if suite is None:
        for name in SCENARIOS:
            yield from cases(name)
    elif suite in SCENARIOS:
        for spec in robust._independent(SEED, FIRST):
            meta = robust._case(suite, *spec, scenario=suite)
            yield dict(meta, sensor_seed=meta['noise_seed'])
    else:
        raise ValueError(f'Unknown holdout suite {suite}')


def grouped(pairs):
    result = {}
    for suite in SCENARIOS:
        rows = [p for p in pairs if p['suite'] == suite]
        if [p['case'] for p in rows] != list(range(FIRST, FIRST+96)):
            raise ValueError(f'Incomplete or reordered holdout for {suite}')
        stats = result[suite] = audit.summarize(rows)
        stats['bands'] = {b:audit.summarize([p for p in rows if p['split']==b])
                          for b,*_ in audit.BANDS}
    return result


def evaluate(out, weights, jobs):
    out.mkdir(parents=True, exist_ok=True)
    hashes = dict(before_sha256=digest(audit.BASELINE), after_sha256=digest(weights))
    specs = list(cases())
    # Both policies run every new case. None of the historical archive is reused.
    tasks = ((weights, m, None, False) for m in specs)
    pairs, episodes, risers, progress = [], [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for p, before, after in pool.map(audit.run_pair, tasks):
            pairs.append(p)
            for row, steps, movement in (before, after):
                episodes.append(row)
                risers.extend(steps)
                progress.append(movement)
            if len(pairs)%16 == 0 or len(pairs) == len(specs):
                print(f"{len(pairs)}/{len(specs)} pairs, {p['suite']} #{p['case']}", flush=True)
    if digest(audit.BASELINE)!=hashes['before_sha256'] or digest(weights)!=hashes['after_sha256']:
        raise RuntimeError('Policy changed during evaluation')
    report = dict(**hashes, holdout_seed=SEED, first_id=FIRST, trials=len(specs),
                  mujoco=mj.__version__, numpy=np.__version__, scenarios=SCENARIOS,
                  bands=audit.BANDS, archive=dict(reused=0),
                  means='Main means use only pairs with both arms active, parked and within 10%.',
                  active_only='Per-mode means on that mode’s active and parked runs, regardless of speed.',
                  common_active='Both arms active and parked, regardless of speed.',
                  stalled='Clean simulation with at least one riser not crossed by all four wheels.',
                  uncrossed_third_ids='First unpassed step is the third, including early terminations.',
                  speed_window='First edge minus 0.25 m to last edge plus 0.25 m, using actual treads.',
                  **grouped(pairs))
    for name, rows in [('pairs',pairs), ('episodes',episodes), ('risers',risers), ('progress',progress)]:
        write_csv(out/(name+'.csv'), rows)
    with (out/'failures.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(r for r in episodes if not r[audit.HIT])
    for label in SCENARIOS:
        group = report[label]
        print(label, group['trials'], 'pairs', 'common', group['shared_hit'],
              *(f"{m} active {group[m]['active_pass']}, hit {group[m][audit.HIT]}, "
                f"stalls {group[m]['stalled']}, missed third {group[m]['uncrossed_third_ids']}"
                for m in audit.MODES), flush=True)
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    evaluate(args.out, args.weights, args.jobs)
