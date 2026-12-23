"""Run both D435 policies from scratch. Score clearance at crossing and support on each tread."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import fast_audit, height_audit
from .d435_run import digest, trial
from .mixed import course
from .mixed_eval import write_csv

BASELINE = Path(__file__).parent/'results/height/timing.npz'
SEED = 94783
REGRESSION_SEED = 94781
PROBES = (582, 951, 764, 1710)
FIELDS = ('edge_mm', 'pre_mm', 'support_ms', 'command_air_ms')
MEASURES = [f'rear{n}_{field}' for n in (2, 3) for field in FIELDS] + ['max_roll_deg', 'max_pitch_deg']
FLAGS = (*fast_audit.FLAGS, 'four_active')


def regression_ids(history):
    """Keep the prior 600, four known cases and four draws per speed/distance/P1 stratum."""
    keep = set(PROBES)
    strata = defaultdict(list)
    for i, (_, speed, offset, seed, x) in history:
        if i > 2193:
            keep.add(i)
        elif i not in keep:
            band = sum(speed >= v for v in (.55, .65, .75))
            strata[band, 2.+offset-x >= 2., seed].append(i)
    rng = np.random.default_rng(REGRESSION_SEED)
    for key in sorted(strata):
        keep.update(rng.choice(strata[key], 4, replace=False).tolist())
    if len(keep) != 700:
        raise ValueError('Expected 24 historical strata and 604 fixed cases')
    return keep


def cases(scope='fresh'):
    if scope == 'fresh':
        yield from enumerate(fast_audit.sampled(SEED), 2794)
    elif scope in ('history', 'regression'):
        prior = list(height_audit.cases())
        keep = regression_ids(prior) if scope == 'regression' else None
        for i, (source, *params) in prior:
            if keep is None or i in keep:
                yield i, ('prior_'+source, *params)
    else:
        raise ValueError(scope)


def differences(pair):
    for key in MEASURES:
        before, after = pair['before_'+key], pair['after_'+key]
        pair['delta_'+key] = None if None in (before, after) else after-before
    edges = (pair['delta_rear2_edge_mm'], pair['delta_rear3_edge_mm'])
    pair['both_higher'] = None if None in edges else int(min(edges) > 0.)


def paired(job):
    i, (source, speed, offset, seed, x), weights = job
    split = 'history' if source.startswith('prior_') else source
    case = dict(case=i, split=split, source=source, speed=speed, distance_m=2.+offset-x,
                offset=offset, start=x, seed=seed)
    world = course('stairs', offset=offset, d435=True)
    pair, episodes, risers = case.copy(), [], []
    for mode, path in (('before', BASELINE), ('after', weights)):
        result, steps, _ = trial(world, path, seed, speed, x, mode)
        row = {**case, **result, 'mode': mode}
        row['four_active'] = int(result['steps_active'] == 4)
        row['missed_steps'] = ' '.join(str(s['step']) for s in steps if not s['active'])
        for number, label in ((2, 'second'), (3, 'third')):
            step = steps[number-1]
            row[label+'_active'] = step['active']
            row[label+'_rear_active'] = step['rear_active']
            for field in FIELDS:
                # A truncated approach is not a zero-height completed crossing.
                # Retain all partial telemetry in risers.csv for diagnosis.
                row[f'rear{number}_{field}'] = (step['rear_'+field]
                                                if step['rear_edge_mm'] is not None else None)
        episodes.append(row)
        risers.extend({**case, 'mode': mode, **step} for step in steps)
        for key in (*FLAGS, 'steps_active', *MEASURES):
            pair[mode+'_'+key] = row[key]
    differences(pair)
    return pair, episodes, risers


def distribution(values):
    """Use only measured values. Zero is observed and does not count as positive."""
    measured = [v for v in values if v is not None]
    n = len(measured)
    positive = sum(v > 0 for v in measured)
    q = height_audit.quantiles(measured) if n else dict.fromkeys(
        ('min', 'p05', 'p25', 'median', 'p75', 'p95', 'max', 'mean'))
    return dict(**q, valid=n, missing=len(values)-n, positive=positive,
                positive_rate=positive/n if n else None,
                zero=sum(v == 0 for v in measured), negative=sum(v < 0 for v in measured))


def summarize(pairs):
    stats = dict(trials=len(pairs))
    for mode in ('before', 'after', 'delta'):
        part = {key: distribution([p[mode+'_'+key] for p in pairs]) for key in MEASURES}
        if mode != 'delta':
            part.update({k: sum(p[mode+'_'+k] for p in pairs) for k in (*FLAGS, 'steps_active')})
            part['rates'] = {k: part[k]/len(pairs) for k in FLAGS}
        stats[mode] = part
    for key in FLAGS:
        delta = [p['after_'+key]-p['before_'+key] for p in pairs]
        stats[key] = dict(gained=delta.count(1), lost=delta.count(-1))
    both = distribution([p['both_higher'] for p in pairs])
    stats.update(both_higher=both['positive'], both_higher_valid=both['valid'],
                 both_higher_missing=both['missing'], both_higher_rate=both['positive_rate'])
    return stats


def contact_report(rows):
    """Check whether positive clearance followed earlier contact and slower travel."""
    by_id = {(r['case'], r['mode'], r['step']): r for r in rows if r['speed'] >= .75}
    ids = sorted({k[0] for k in by_id})
    report = dict(fast=len(ids))
    for step in (2, 3, 4):
        group = {}
        for mode in ('before', 'after'):
            sample = [by_id[i, mode, step] for i in ids]
            valid = [r for r in sample if r['rear_edge_ms'] is not None]
            pos = [r for r in valid if r['rear_edge_mm'] > 0]
            def prior(r):
                t = r['rear_first_ms']
                return t is not None and t < r['rear_edge_ms']
            group[mode] = dict(valid=len(valid), positive=len(pos),
                               touched_first=sum(map(prior, valid)),
                               positive_with_earlier_contact=sum(map(prior, pos)))
            for field in ('rear_edge_ms','rear_loaded_ms'):
                group[mode][field] = distribution([r[field] for r in sample])
            group[mode]['touch_to_edge_ms'] = distribution([
                r['rear_edge_ms']-r['rear_first_ms'] if r['rear_first_ms'] is not None else None
                for r in valid])
        for field in ('rear_edge_ms', 'rear_loaded_ms'):
            values = []
            for i in ids:
                a, b = (by_id[i, m, step][field] for m in ('before', 'after'))
                values.append(None if None in (a, b) else b-a)
            group['delta_'+field] = distribution(values)
        report[f'step{step}'] = group
    return report


def audit(out, weights, jobs, scope='fresh'):
    out.mkdir(parents=True, exist_ok=True)
    hashes = digest(BASELINE), digest(weights)
    suite = list(cases(scope))
    pairs, episodes, risers = [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for pair, rows, steps in pool.map(paired, ((i, case, weights) for i, case in suite)):
            pairs.append(pair)
            episodes.extend(rows)
            risers.extend(steps)
            if len(pairs)%100 == 0:
                print(f'{len(pairs)}/{len(suite)} pairs', flush=True)
    if hashes != (digest(BASELINE), digest(weights)):
        raise RuntimeError('Weights changed during the paired audit')
    write_csv(out/'pairs.csv', pairs)
    write_csv(out/'episodes.csv', episodes)
    write_csv(out/'risers.csv', risers)
    (out/'contacts.json').write_text(json.dumps(contact_report(risers), indent=2, allow_nan=False)+'\n')
    with (out/'failures.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(row for row in episodes if not row['active_pass'])

    stats = dict(scope=scope, before_sha256=hashes[0], after_sha256=hashes[1],
                 mujoco=mj.__version__, numpy=np.__version__, archived_before=0)
    if scope == 'fresh':
        stats.update(holdout_seed=SEED, fresh_mix_fast_fraction=.60)
        groups = dict(fast=[p for p in pairs if p['split'] == 'fast'],
                      standard=[p for p in pairs if p['split'] == 'standard'], fresh_mix=pairs)
    else:
        groups = {scope: pairs, 'prior600': [p for p in pairs if p['case'] > 2193],
                  'probes': [p for p in pairs if p['case'] in PROBES],
                  'history_fast': [p for p in pairs if p['speed'] >= .75],
                  'history_standard': [p for p in pairs if p['speed'] < .75]}
        if scope == 'regression':
            stats['regression_seed'] = REGRESSION_SEED
            groups['stratified'] = [p for p in pairs if p['case'] <= 2193 and p['case'] not in PROBES]
    for name, group in groups.items():
        s = stats[name] = summarize(group)
        print(name, len(group), 'both clearances higher', s['both_higher'], '/', s['both_higher_valid'],
              'active and parked', s['before']['active_pass'], '->', s['after']['active_pass'], flush=True)
    (out/'summary.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--history-only', dest='scope', action='store_const', const='history')
    group.add_argument('--regression', dest='scope', action='store_const', const='regression')
    parser.set_defaults(scope='fresh')
    args = parser.parse_args()
    audit(args.out, args.weights, args.jobs, args.scope)
