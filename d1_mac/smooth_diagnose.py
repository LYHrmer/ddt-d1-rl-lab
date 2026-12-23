"""Reproduce a local sensitivity check after the historical regression.

The grid includes the failed approach. It is neither independent test data
nor part of controller selection.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .mixed_eval import write_csv
from .smooth_audit import BASELINE, cases
from .smooth_select import evaluate


def neighborhood():
    _, speed, _, seed, x = dict(cases(True))[3353]
    for dv in (0., -.002, .002, -.010, .010):
        for dx in (0., -.007, .007, -.045, .045):
            yield 'mid', seed, speed + dv, x + dx


def diagnose(destination, jobs):
    root = Path(__file__).parent / 'results/smooth'
    policies = [root/'smooth.npz', root/'train/policy-056.npz',
                root/'train/policy-064.npz', BASELINE]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for policy in policies:
            batch = list(pool.map(evaluate, [(policy, spec, 'debug') for spec in neighborhood()]))
            print(policy.stem, 'active', sum(r['active'] for r in batch),
                  'within speed band and active', sum(r['hit'] for r in batch), 'of', len(batch))
            rows.extend(batch)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_csv(destination, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    diagnose(args.destination, args.jobs)
