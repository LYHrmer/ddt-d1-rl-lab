"""Rerun D435 policies in pairs. Measure speed and pre-crossing impulse together."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import clear_audit
from .d435_run import digest
from .mixed_eval import write_csv
from .pace_run import BASE, run_episode

BASELINE = BASE
SEED = 108743
PROBES = (764, 1710)
STRATA = (('fast', 180, .75, .80), ('standard', 120, .45, .75))
AXLES = ('front', 'rear')
FLAGS = ('park_pass', 'active_pass', 'active_within_10pct', 'active_traverse_within_10pct',
         'all_free',
         'front_all_free', 'rear_all_free', 'rear2_active', 'rear3_active',
         *(f'{a}{n}_free' for a in AXLES for n in range(1, 5)))
MEASURES = ('stair_mps', 'speed_ratio', 'abs_error_mps', 'traverse_s', 'traverse_mps',
            'traverse_ratio', 'traverse_rmse_mps', 'traverse_min_mps', 'traverse_max_mps',
            'max_pitch_deg', 'max_roll_deg', 'total_impulse_ns', 'front_impulse_ns', 'rear_impulse_ns',
            *(f'{a}{n}_{k}' for a in AXLES for n in range(1, 5)
              for k in ('impulse_ns', 'margin_mm')),
            *(f'rear{n}_{k}' for n in (2, 3) for k in ('pre_mm', 'edge_mm', 'support_ms')))
JOINT = ('active_no_slower_less_impulse', 'active_closer_less_impulse',
         'active_within_10pct_less_impulse', 'active_traverse_within_10pct_less_impulse',
         'active_traverse_no_slower_less_impulse', 'active_lower_rmse_less_impulse', 'rear_both_lower')


def cases(regression=False):
    """Preserve the preceding 600 IDs and the two replay probes. Keep new IDs disjoint."""
    if regression:
        for i, case in clear_audit.cases('regression'):
            if i in PROBES:
                yield i, ('probe', *case[1:])
        for i, case in clear_audit.cases():
            yield i, ('prior_'+case[0], *case[1:])
        return
    rng = np.random.default_rng(SEED)
    index = 3394
    for label, count, low, high in STRATA:
        for i in range(count):
            speed = float(rng.uniform(low, high))
            distance = float(rng.uniform(1.65, 2.35))
            yield index, (label, speed, 0., 41+i%3, 2.-distance)
            index += 1


def annotate(row, steps):
    """Mask incomplete crossings in distributions. Keep raw sensor scores in risers.csv."""
    if [s['step'] for s in steps] != [1, 2, 3, 4]:
        raise ValueError('Expected four ordered risers')
    v = row['stair_mps']
    row['speed_ratio'] = None if v is None else v / row['speed']
    row['abs_error_mps'] = None if v is None else abs(v-row['speed'])
    row['active_within_10pct'] = int(row['active_pass'] and v is not None
                                      and .9 <= row['speed_ratio'] <= 1.1)
    vt = row['traverse_mps']
    row['traverse_ratio'] = None if vt is None else vt / row['speed']
    row['active_traverse_within_10pct'] = int(row['active_pass'] and vt is not None
                                               and .9 <= row['traverse_ratio'] <= 1.1)
    row['missed_steps'] = ' '.join(str(s['step']) for s in steps if not s['active'])
    for axle in AXLES:
        for s in steps:
            n = s['step']
            measured = s[axle+'_edge_mm'] is not None
            row[f'{axle}{n}_free'] = int(measured and s[axle+'_free'])
            fields = ['impulse_ns', 'margin_mm']
            if axle == 'rear' and n in (2, 3):
                fields += ['pre_mm', 'edge_mm', 'support_ms']
                row[f'rear{n}_active'] = int(s['rear_active'])
            for key in fields:
                row[f'{axle}{n}_{key}'] = s[axle+'_'+key] if measured else None
        impulses = [row[f'{axle}{n}_impulse_ns'] for n in range(1, 5)]
        row[axle+'_impulse_ns'] = None if None in impulses else sum(impulses)
        row[axle+'_all_free'] = int(all(row[f'{axle}{n}_free'] for n in range(1, 5)))
    totals = [row[a+'_impulse_ns'] for a in AXLES]
    row['total_impulse_ns'] = None if None in totals else sum(totals)
    row['all_free'] = int(all(row[a+'_all_free'] for a in AXLES))


def differences(pair):
    for k in MEASURES:
        a, b = pair['before_'+k], pair['after_'+k]
        pair['delta_'+k] = None if None in (a, b) else b-a
    dv = pair['delta_stair_mps']
    di = pair['delta_total_impulse_ns']
    active = pair['after_active_pass']
    # Unmeasured trials never earn joint success. Count all trials in the denominator.
    saved = active and di is not None and di < 0 and dv is not None
    pair['active_no_slower_less_impulse'] = int(saved and dv >= 0)
    pair['active_closer_less_impulse'] = int(saved and pair['delta_abs_error_mps'] < 0)
    pair['active_within_10pct_less_impulse'] = int(saved and pair['after_active_within_10pct'])
    dt, dr = pair['delta_traverse_mps'], pair['delta_traverse_rmse_mps']
    pair['active_traverse_within_10pct_less_impulse'] = int(saved and pair['after_active_traverse_within_10pct'])
    pair['active_traverse_no_slower_less_impulse'] = int(saved and dt is not None and dt >= 0)
    pair['active_lower_rmse_less_impulse'] = int(saved and dr is not None and dr < 0)
    rear = [pair[f'delta_rear{n}_impulse_ns'] for n in (2, 3)]
    pair['rear_both_lower'] = int(None not in rear and max(rear) < 0)


def paired(job):
    i, (source, speed, offset, seed, x), weights = job
    if offset != 0.:
        raise ValueError('Pace requires stairs at x = 2 m')
    case = dict(case=i, source=source, split='fast' if speed >= .75 else 'standard',
                speed=speed, distance_m=2.-x, offset=offset, start=x, seed=seed)
    pair, rows, risers = case.copy(), [], []
    for mode, path in (('before', BASELINE), ('after', weights)):
        result, steps, _ = run_episode(path, seed, speed, x)
        row = {**case, **result, 'mode': mode}
        annotate(row, steps)
        rows.append(row)
        risers.extend({**case, 'mode': mode, **s} for s in steps)
        for key in (*FLAGS, *MEASURES):
            pair[mode+'_'+key] = row[key]
    differences(pair)
    return pair, rows, risers


def summarize(pairs):
    stats = dict(trials=len(pairs), command_mps=clear_audit.distribution([p['speed'] for p in pairs]))
    for mode in ('before', 'after', 'delta'):
        part = stats[mode] = {key: clear_audit.distribution([p[mode+'_'+key] for p in pairs])
                              for key in MEASURES}
        if mode != 'delta':
            part.update({key: sum(p[mode+'_'+key] for p in pairs) for key in FLAGS})
    for key in FLAGS:
        changes = [p['after_'+key]-p['before_'+key] for p in pairs]
        stats[key] = dict(gained=changes.count(1), lost=changes.count(-1))
    stats.update({key: sum(p[key] for p in pairs) for key in JOINT})
    return stats


def audit(out, weights, jobs, regression=False):
    out.mkdir(parents=True, exist_ok=True)
    hashes = digest(BASELINE), digest(weights)
    suite = list(cases(regression))
    pairs, episodes, risers = [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for pair, rows, steps in pool.map(paired, ((i, case, weights) for i, case in suite)):
            pairs.append(pair)
            episodes.extend(rows)
            risers.extend(steps)
            if len(pairs)%100 == 0:
                print(f'{len(pairs)}/{len(suite)} pairs', flush=True)
    if hashes != (digest(BASELINE), digest(weights)):
        raise RuntimeError('Weights changed during audit')
    write_csv(out/'pairs.csv', pairs)
    write_csv(out/'episodes.csv', episodes)
    write_csv(out/'risers.csv', risers)
    with (out/'failures.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(row for row in episodes if not row['active_pass'])

    stats = dict(before_sha256=hashes[0], after_sha256=hashes[1], archived_before=0,
                 mujoco=mj.__version__, numpy=np.__version__)
    groups = {name: [p for p in pairs if p['split'] == name] for name, *_ in STRATA}
    if regression:
        stats.update(scope='regression', prior_seed=clear_audit.SEED, probe_ids=PROBES)
        groups.update(regression=pairs, prior600=[p for p in pairs if p['case'] not in PROBES])
    else:
        stats.update(scope='fresh', holdout_seed=SEED, fresh_mix_fast_fraction=.60)
        groups['fresh_mix'] = pairs
    for name, group in groups.items():
        s = stats[name] = summarize(group)
        print(name, len(group), 'active and parked', s['before']['active_pass'], '->',
              s['after']['active_pass'], 'active, no slower, lower impulse',
              s['active_no_slower_less_impulse'], flush=True)
    (out/'summary.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--regression', action='store_true')
    args = parser.parse_args()
    audit(args.out, args.weights, args.jobs, args.regression)
