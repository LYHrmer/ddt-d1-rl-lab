"""Confirmation sample after the initial 32 wide-speed trials. No fitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .test_grip_adaptive import observation, pair, samples, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    seed = 320419
    rng = np.random.default_rng(seed)
    # Replicate the wide distribution with an independent stream.
    cases = [('repeat', f'repeat{i}', d, rng.uniform(.45, .80))
             for i, d in enumerate(samples(rng, 96))]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [observation(c, result) for c, result in zip(cases, pool.map(pair, cases), strict=True)]
    stats = summary(rows)
    result = dict(seed=seed, baseline='e3f47f0', summary=stats, cases=rows)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
