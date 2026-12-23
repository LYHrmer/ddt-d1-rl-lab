"""Isolate timing and amplitude corrections from the same frozen D435 controller."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import clear_audit as audit
from .clear_policy import SCHEMA, SHAPE_W
from .d435_run import digest, trial
from .mixed import course
from .mixed_eval import write_csv

MODES = ('timing', 'amplitude')


def masked_models(raw):
    """Leave the base networks and gains intact. Zero only the excluded latent rows."""
    with np.load(BytesIO(raw), allow_pickle=False) as checkpoint:
        data = dict(checkpoint)
    residual = data.pop('residual')
    if (data['schema'].item() != SCHEMA or residual.shape != SHAPE_W
            or not np.isfinite(residual).all()):
        raise ValueError('Expected a finite four-action clearance policy')
    models = {}
    for name, disabled in [('timing', slice(2, 4)), ('amplitude', slice(0, 2))]:
        masked = residual.copy()
        masked[disabled] = 0.
        buf = BytesIO()
        np.savez(buf, residual=masked, **data)
        models[name] = buf.getvalue()
    return models


def evaluate(job):
    index, (source, speed, offset, seed, x), models = job
    pair = dict(case=index, split=source, source=source, speed=speed, distance_m=2.+offset-x,
                offset=offset, start=x, seed=seed)
    world = course('stairs', offset=offset, d435=True)
    for mode in MODES:
        row, steps, _ = trial(world, BytesIO(models[mode]), seed, speed, x, mode)
        row['four_active'] = int(row['steps_active'] == 4)
        for n, label in ((2, 'second'), (3, 'third')):
            step = steps[n-1]
            row[label+'_active'] = step['active']
            row[label+'_rear_active'] = step['rear_active']
            for field in audit.FIELDS:
                row[f'rear{n}_{field}'] = (step['rear_'+field]
                                          if step['rear_edge_mm'] is not None else None)
        for key in (*audit.FLAGS, 'steps_active', *audit.MEASURES):
            pair[mode+'_'+key] = row[key]
    return pair


def summarize(pairs):
    stats = dict(trials=len(pairs), holdout_seed=audit.SEED, split='fast',
                 mujoco=mj.__version__, numpy=np.__version__)
    for mode in MODES:
        part = {k: sum(p[mode+'_'+k] for p in pairs) for k in (*audit.FLAGS, 'steps_active')}
        part['rates'] = {k: part[k]/len(pairs) for k in audit.FLAGS}
        for key in audit.MEASURES:
            part[key] = audit.distribution([p[mode+'_'+key] for p in pairs])
        stats[mode] = part
    return stats


def ablation(out, weights, jobs):
    raw = weights.read_bytes()
    checksum = sha256(raw).hexdigest()
    models = masked_models(raw)
    tasks = [(i, case, models) for i, case in audit.cases('fresh') if case[0] == 'fast']
    pairs = []
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        for pair in workers.map(evaluate, tasks):
            pairs.append(pair)
            if len(pairs)%60 == 0:
                print(f'{len(pairs)}/{len(tasks)} pairs', flush=True)
    if digest(weights) != checksum:
        raise RuntimeError('Frozen policy changed during ablation')
    stats = summarize(pairs)
    stats['weights_sha256'] = checksum
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'ablation.csv', pairs)
    (out/'ablation.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')
    for name in MODES:
        print(name, 'active and parked', stats[name]['active_pass'], 'median edge mm',
              *(stats[name][f'rear{i}_edge_mm']['median'] for i in (2, 3)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    ablation(args.out, args.weights, args.jobs)
