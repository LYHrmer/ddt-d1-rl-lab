"""Refine the command-change policy around the braking onset with timing jitter."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .mixed_eval import write_csv
from .stride_policy import HIGH, LOW, STD, load, save
from .stride_train import SPLIT, task, selection_cases, score

SEED = 22048131


def refine(source, out, jobs):
    t0 = perf_counter()
    out.mkdir(exist_ok=False, parents=True)
    mu = load(source/'policy.json').copy()
    rng = np.random.default_rng(SEED)
    sigma = STD * .76
    candidates, history, train, validation = [mu.copy()], [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(3):
            shifts = (0., -.22, (-.30,-.18,-.26)[i], (.12,.2,.06)[i])
            cases = [task(SPLIT, 48131, shift=d) for d in shifts]
            z = rng.normal(size=(6, len(mu)))
            pop = np.clip(mu+sigma*np.vstack((z,-z)), LOW, HIGH)
            ranking = score(pool, cases, pop, i, train)
            elite = pop[[r['member'] for r in ranking[:3]]]
            mu = .2*mu + .8*elite.mean(axis=0)
            sigma = np.maximum(.2*STD, .6*sigma+.4*elite.std(axis=0))
            history.append(pop)
            candidates.extend(elite[:2])
            np.savez(out/'search.npz', weights=history, options=candidates)
            write_csv(out/'train.csv', train)
            print(i, ranking[0], round(perf_counter()-t0, 2), flush=True)
        # Include the winner of the preceding round. Preserve all twelve
        # standard runs plus the previous release's lift rates before ranking.
        table = score(pool, selection_cases(), candidates, len(history), validation, validate=True)
        write_csv(out/'validation.csv', validation)
    save(out/'policy.json', candidates[table[0]['member']])
    report = dict(seed=SEED, jobs=jobs, train=len(train), selection=len(validation),
                  candidates=table, chosen=table[0], elapsed_s=perf_counter()-t0)
    (out/'fit.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('selected', table[0], report['elapsed_s'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--jobs', type=int, choices=range(1, 9), default=5)
    args = p.parse_args()
    refine(args.source, args.out, args.jobs)
