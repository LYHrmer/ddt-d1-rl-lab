"""Paired, stratified D1 evaluation against the frozen pace controller."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import pace_audit as pace
from .clear_audit import distribution
from .d435_run import digest
from .mixed_eval import write_csv
from .pace_metrics import PaceAudit
from .pace_run import run_episode

BASELINE = Path(__file__).parent/'results/pace/pace.npz'
SEED = 240612
BANDS = (('low', .45, .55), ('mid', .55, .75), ('fast', .75, .80))
FLAGS = ('overspeed', 'underspeed', 'within')
CONTACT = ('upward_impulse_ns', 'precontact_ms')
MEASURES = ('bias_mps', 'bias_pct', 'abs_bias_mps', 'upward_impulse_ns',
            *(f'{axle}_{key}' for axle in pace.AXLES for key in CONTACT),
            *(f'{axle}{n}_{key}' for axle in pace.AXLES for n in range(1, 5) for key in CONTACT))
JOINT = ('both_active', 'both_active_within', 'active_within_lower_impulses',
         'both_active_within_lower_impulses')


def cases(regression=False):
    """Jitter each command and distance bin once per band and P1, pairing bins at random."""
    if regression:
        for historical, label in ((False, 'prior300'), (True, 'prior602')):
            for i, spec in pace.cases(historical):
                yield i, (label, *spec[1:])
        return
    rng = np.random.default_rng(SEED)
    i = 3814  # 3694–3813 are reserved for the ablation suite.
    n = 40
    for label, lo, hi in BANDS:
        for seed in (41, 42, 43):
            commands = lo + (hi-lo)*(np.arange(n)+rng.random(n))/n
            distances = 1.65 + .70*(rng.permutation(n)+rng.random(n))/n
            for speed, distance in zip(commands, distances):
                yield i, (label, float(speed), 0., seed, 2.-float(distance))
                i += 1


def vertical_force(contact, force, wheel):
    """Signed world z force on the wheel. MuJoCo reports contact-frame force on geom2."""
    sign = 1. if contact.geom2 == wheel else -1.
    return sign * float(contact.frame[2::3] @ force[:3])


class SupportAudit(PaceAudit):
    """Observe extra components of existing solver contacts without changing the controller."""
    def __init__(self, *args):
        super().__init__(*args)
        self.upward = {s: [0.]*4 for s in self.stairs}

    def pre_contact(self, p, i, step, j):
        super().pre_contact(p, i, step, j)
        # Include both tangential forces. Downward force cannot cancel support elsewhere.
        fz = vertical_force(p.d.contact[i], self.force, p.w[j])
        self.upward[step][j] += .002 * max(0., fz)

    def metrics(self, p, term):
        row = super().metrics(p, term)
        for s, detail in zip(self.stairs, self.detail):
            detail['front_upward_impulse_ns'] = sum(self.upward[s][:2])
            detail['rear_upward_impulse_ns'] = sum(self.upward[s][2:])
        return row


def annotate(row, steps):
    pace.annotate(row, steps)
    ratio = row['traverse_ratio']
    row['overspeed'] = int(ratio is not None and ratio > 1.10)
    row['underspeed'] = int(ratio is not None and ratio < .90)
    row['within'] = int(ratio is not None and .90 <= ratio <= 1.10)
    row['bias_pct'] = None if ratio is None else 100*(ratio-1.)
    row['bias_mps'] = None if ratio is None else row['traverse_mps']-row['speed']
    row['abs_bias_mps'] = None if ratio is None else abs(row['bias_mps'])
    for axle in pace.AXLES:
        for key in CONTACT:
            for s in steps:
                row[f"{axle}{s['step']}_{key}"] = (None if s[axle+'_edge_mm'] is None
                                                    else s[axle+'_'+key])
            values = [row[f'{axle}{n}_{key}'] for n in range(1, 5)]
            row[axle+'_'+key] = None if None in values else sum(values)
    totals = [row[axle+'_upward_impulse_ns'] for axle in pace.AXLES]
    row['upward_impulse_ns'] = None if None in totals else sum(totals)


def differences(pair):
    pace.differences(pair)
    for key in MEASURES:
        a, b = pair['before_'+key], pair['after_'+key]
        pair['delta_'+key] = None if None in (a, b) else b-a
    pair['both_active'] = pair['before_active_pass'] * pair['after_active_pass']
    ok = pair['after_active_traverse_within_10pct']
    pair['both_active_within'] = ok * pair['before_active_traverse_within_10pct']
    saved = all(pair[k] is not None and pair[k] < 0
                for k in ('delta_total_impulse_ns', 'delta_upward_impulse_ns'))
    pair['active_within_lower_impulses'] = int(ok and saved)
    pair['both_active_within_lower_impulses'] = int(pair['both_active_within'] and saved)


def paired(job):
    i, (source, speed, offset, seed, x), weights = job
    if offset != 0.:
        raise ValueError('Expected a 2 m stair approach')
    band = 'low' if speed < .55 else ('mid' if speed < .75 else 'fast')
    meta = dict(case=i, source=source, split=band, speed=speed, distance_m=2.-x,
                offset=offset, start=x, seed=seed)
    pair, episodes, risers = meta.copy(), [], []
    for mode, path in (('before', BASELINE), ('after', weights)):
        row, steps, _ = run_episode(path, seed, speed, x, audit_type=SupportAudit)
        row.update(meta, mode=mode)
        annotate(row, steps)
        episodes.append(row)
        risers.extend(dict(**meta, mode=mode, **s) for s in steps)
        for key in (*pace.FLAGS, *pace.MEASURES, *FLAGS, *MEASURES):
            pair[mode+'_'+key] = row[key]
    differences(pair)
    return pair, episodes, risers


def summarize(pairs):
    stats = pace.summarize(pairs)
    for mode in ('before', 'after', 'delta'):
        for key in MEASURES:
            stats[mode][key] = distribution([p[mode+'_'+key] for p in pairs])
        if mode != 'delta':
            for key in FLAGS:
                stats[mode][key] = sum(p[mode+'_'+key] for p in pairs)
    for key in FLAGS:
        changes = [p['after_'+key]-p['before_'+key] for p in pairs]
        stats[key] = dict(gained=changes.count(1), lost=changes.count(-1))
    stats.update({key: sum(p[key] for p in pairs) for key in JOINT})
    return stats


def representative(pairs, band):
    """Choose a typical jointly active run, independently of the baseline's scores."""
    keys = ('after_traverse_rmse_mps', 'after_total_impulse_ns')
    group = [p for p in pairs if p['split'] == band and p['both_active']
             and all(p[k] is not None for k in keys)]
    if not group:
        return None
    values = np.array([[p[k] for k in keys] for p in group])
    lo, median, hi = np.percentile(values, [25, 50, 75], axis=0)
    scores = (abs(values-median)/np.maximum(hi-lo, 1e-8)).sum(axis=1)
    p = min(zip(scores, group), key=lambda item: (item[0], item[1]['case']))[1]
    return dict(case=p['case'], seed=p['seed'], speed=p['speed'], x=p['start'])


def audit(out, weights, jobs, regression=False):
    out.mkdir(parents=True, exist_ok=True)
    suite = list(cases(regression))
    hashes = digest(BASELINE), digest(weights)
    pairs, episodes, risers = [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for pair, rows, steps in pool.map(paired, ((i, spec, weights) for i, spec in suite)):
            pairs.append(pair)
            episodes.extend(rows)
            risers.extend(steps)
            if len(pairs)%40 == 0 or len(pairs) == len(suite):
                print(f'{len(pairs)}/{len(suite)} pairs', flush=True)
    if hashes != (digest(BASELINE), digest(weights)):
        raise RuntimeError('Policy changed during evaluation')
    write_csv(out/'pairs.csv', pairs)
    write_csv(out/'episodes.csv', episodes)
    write_csv(out/'risers.csv', risers)
    with (out/'failures.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(r for r in episodes if not r['active_pass'])
    stats = dict(scope='regression' if regression else 'fresh', before_sha256=hashes[0],
                 after_sha256=hashes[1], mujoco=mj.__version__, numpy=np.__version__,
                 archived_before=0, bands=BANDS, holdout_seed=None if regression else SEED)
    groups = {band: [p for p in pairs if p['split'] == band] for band, *_ in BANDS}
    groups['all'] = pairs
    if regression:
        groups.update({k: [p for p in pairs if p['source'] == k] for k in ('prior300', 'prior602')})
    else:
        demos = {k: representative(pairs, k) for k in ('low', 'fast')}
        (out/'cases.json').write_text(json.dumps(demos, indent=2, allow_nan=False)+'\n')
    for label, group in groups.items():
        s = stats[label] = summarize(group)
        print(label, len(group), 'pairs', *(f"{key} {s['before'][key]} -> {s['after'][key]}"
              for key in ('active_pass', 'overspeed', 'within')), flush=True)
    (out/'summary.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--regression', action='store_true')
    args = parser.parse_args()
    audit(args.out, args.weights, args.jobs, args.regression)
