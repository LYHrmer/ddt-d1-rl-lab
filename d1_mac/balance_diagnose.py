"""Reproduce the post-evaluation local grid and a 2 ms trace for #5180."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

from .advance_diagnose import measure
from .advance_trace import TraceAudit
from .balance_audit import BASELINE, cases
from .d435_run import digest
from .mixed_eval import write_csv
from .pace_run import run_episode


def grid():
    band, speed, offset, seed, x = dict(cases())[5180]
    if offset != 0:
        raise ValueError('Expected a stationary staircase')
    for dv in (0., -.002, .002, -.010, .010):
        for dx in (0., -.007, .007, -.045, .045):
            yield band, seed, speed+dv, x+dx


def diagnose(root, weights, jobs):
    report = json.loads((root/'summary.json').read_text())
    policies = [(BASELINE, 'before'), (weights, 'after')]
    for path, mode in policies:
        if digest(path) != report[mode+'_sha256']:
            raise ValueError(f'Weights mismatch for {mode}')
    with (root/'pairs.csv').open() as f:
        source = next(r for r in csv.DictReader(f) if r['case']=='5180')
    _, seed, speed, x = next(grid())
    if (seed, speed, x) != (int(source['seed']), float(source['speed']), float(source['start'])):
        raise ValueError('Unexpected initial state for #5180')
    specs = [(path, mode, i, spec) for i, spec in enumerate(grid()) for path, mode in policies]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(measure, specs))
    trace = []
    for path, mode in policies:
        group = [r for r in rows if r['mode']==mode]
        if abs(group[0]['actual']-float(source[mode+'_traverse_mps'])) > 1e-8:
            raise ValueError('Speed does not match the paired audit')
        episode, steps, _ = run_episode(path, seed, speed, x, audit_type=TraceAudit)
        start = steps[1]['rear_flex_ms']+20
        for r in episode['positions']:
            if 4350 <= r['time_ms'] <= 5400:
                trace.append(dict(case=5180, mode=mode, speed=speed, **r,
                                  in_dx180=int(start <= r['time_ms'] < start+180)))
        print(mode, len(group), 'active', sum(r['active'] for r in group),
              'within speed band and active', sum(r['hit'] for r in group))
    write_csv(root/'near5180.csv', rows)
    write_csv(root/'trace5180.csv', trace)
    demo = json.loads((root/'cases.json').read_text())
    demo['mid'] = dict(case=5180, seed=seed, speed=speed, x=x)
    (root/'slowdown.json').write_text(json.dumps(demo, indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    diagnose(args.root, args.weights, args.jobs)
