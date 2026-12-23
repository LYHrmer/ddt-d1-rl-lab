"""Select D435 timing weights on three known demos and a separate development set."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import shutil

import numpy as np

from .d435_run import digest, trial
from .mixed import course
from .mixed_eval import write_csv
from .timing_train import margins, stair_case

DEV_SEED = 74012


def development():
    # Keep these three previously shown approaches separate from unseen trials.
    yield 'original', .60, -.17, 43, .083
    yield 'slow', .45, -.17, 43, .083
    yield 'third', .60, .19, 43, .083
    rng = np.random.default_rng(DEV_SEED)
    for i in range(90):
        speed, x = stair_case(rng)
        yield 'dev', speed, 0., 41+i%3, x


@lru_cache(maxsize=3)
def scene(offset):
    return course('stairs', offset=offset, d435=True)


def check(job):
    weights, (split, speed, offset, seed, x) = job
    row, detail, _ = trial(scene(offset), weights, seed, speed, x, 'candidate')
    third = detail[2]
    return dict(checkpoint=weights.stem, split=split, speed=speed, distance_m=2.+offset-x,
                seed=seed, park=row['park_pass'], active=row['active_pass'],
                steps=row['steps_active'], third=third['active'],
                rear3_mm=third['rear_pre_mm'], rear3_ms=third['rear_command_air_ms'],
                margin=min(margins(detail)), pitch=row['max_pitch_deg'])


def score(batch):
    fixed = [r for r in batch if r['split']!='dev']
    rand = [r for r in batch if r['split']=='dev']
    # Prefer a fix that preserves both earlier successes and consistent parking.
    return dict(probes=sum(r['active'] for r in fixed),
                park=sum(r['park'] for r in rand),
                active=sum(r['active'] for r in rand),
                third=sum(r['third'] for r in rand),
                tail_margin=float(np.mean(sorted(r['margin'] for r in rand)[:max(1,len(rand)//10)])))


def select(out, jobs):
    folder = out/'train'
    candidates = [folder/'initial.npz', *sorted(folder.glob('policy-*.npz'))]
    if len(candidates)<2 or not (folder/'training.json').is_file():
        raise ValueError('Finish randomized training before selecting a policy')
    stats, rows = {}, []
    cases = list(development())
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for path in candidates:
            batch = list(pool.map(check, [(path, case) for case in cases]))
            stats[path.stem] = score(batch)
            rows.extend(batch)
            print(path.stem, stats[path.stem], flush=True)
    write_csv(out/'development.csv', rows)
    def rank(path):
        s = stats[path.stem]
        return (s['probes']==3, s['park'], s['active'], s['third'], s['tail_margin'])
    best = max(candidates, key=rank)
    dest = out/'timing-only.npz'
    shutil.copyfile(best, dest)
    result = dict(seed=DEV_SEED, candidates=stats, selected=best.stem, sha256=digest(dest))
    (out/'selection.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Selected', best.stem, result['sha256'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    select(args.out, args.jobs)
