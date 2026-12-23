"""Recompute time above/below command and near-stop duration on the D1 speed window."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from . import drive_audit as audit
from .balance_load import overlap
from .clear_audit import distribution
from .d435_run import digest
from .mixed_eval import write_csv
from .pace_run import run_episode
from .smooth_audit import annotate
from .split_audit import SupportAudit

CHECK = ('active_pass', 'park_pass', 'active_traverse_within_10pct', 'traverse_s',
         'traverse_mps', 'traverse_min_mps', 'traverse_max_mps', 'traverse_rmse_mps',
         'speed_std_mps', 'speed_span_mps', 'bias_pct', 'peak_overspeed', 'max_pitch_deg')
SPEED = ('over_pct', 'under_pct', 'in_band_pct', 'over_ms', 'under_ms', 'near_stop_ms',
         'reverse_ms', 'excess_m', 'deficit_m', 'excess_mps', 'deficit_mps', 'excess_pct')
SUMMARY = (*SPEED, 'traverse_s', 'traverse_mps', 'traverse_min_mps', 'traverse_max_mps',
           'traverse_rmse_mps', 'speed_std_mps', 'speed_span_mps', 'bias_pct')
MODES = ('before', 'after')


def integrate(command, samples, reference):
    """Samples are signed 2 ms displacements / 2 ms and their in-window durations."""
    duration = reference['traverse_s']
    if duration is None:
        return dict.fromkeys(SPEED)
    if command <= 0. or duration <= 0. or not samples:
        raise ValueError('Missing speed command or interval')
    velocities, dt = np.array(samples, dtype=float).T
    if np.any(dt <= 0.) or np.any(dt > .002 + 1.e-12):
        raise ValueError('Invalid overlap with a 2 ms physics interval')
    # Check time alignment independently of the shock and threshold statistics.
    measured = (dt.sum(), dt @ velocities / duration, velocities.min(), velocities.max(),
                math.sqrt(dt @ ((velocities-command)**2) / duration))
    expected = tuple(reference[k] for k in ('traverse_s', 'traverse_mps', 'traverse_min_mps',
                                            'traverse_max_mps', 'traverse_rmse_mps'))
    np.testing.assert_allclose(measured, expected, rtol=0., atol=1.e-10)
    high, low = 1.1*command, .9*command
    over = float(dt[velocities > high].sum())
    under = float(dt[velocities < low].sum())
    inside = float(dt[(low <= velocities) & (velocities <= high)].sum())
    excess = float(dt @ np.maximum(velocities-high, 0.))
    deficit = float(dt @ np.maximum(low-velocities, 0.))
    return dict(over_pct=100.*over/duration, under_pct=100.*under/duration,
                in_band_pct=100.*inside/duration, over_ms=1000.*over, under_ms=1000.*under,
                near_stop_ms=1000.*float(dt[velocities < .1].sum()),
                reverse_ms=1000.*float(dt[velocities < 0.].sum()),
                excess_m=excess, deficit_m=deficit, excess_mps=excess/duration,
                deficit_mps=deficit/duration, excess_pct=100.*excess/(command*duration))


class SpeedAudit(SupportAudit):
    """Use qpos at t+2 ms and the previous x at t, just as in PaceAudit."""
    def __init__(self, *args):
        super().__init__(*args)
        self.samples = []

    def record(self, p, action):
        tick, x0 = self.count, self.last_x
        super().record(p, action)
        dt = overlap(tick, self.times)
        if dt > 0.:
            self.samples.append(((float(p.d.qpos[0])-x0)/.002, dt))

    def metrics(self, p, term):
        row = super().metrics(p, term)
        row.update(integrate(self.command, self.samples, row))
        return row


def measure(task):
    path, meta, mode = task
    row, steps, _ = run_episode(path, meta['seed'], meta['speed'], meta['start'],
                                audit_type=SpeedAudit)
    annotate(row, steps)
    return dict(**meta, mode=mode, **{k:row[k] for k in (*CHECK, *SPEED)})


def verify(row, reference):
    for k in (*CHECK, 'speed', 'start', 'case', 'seed', 'offset', 'distance_m'):
        v = reference[k]
        if (None if v == '' else float(v)) != row[k]:
            raise ValueError(f"Speed replay mismatch in #{row['case']} {row['mode']} {k}")


def summarize(rows):
    groups = {mode:{r['case']:r for r in rows if r['mode']==mode} for mode in MODES}
    before, after = groups.values()
    if not before or before.keys()!=after.keys() or len(rows)!=2*len(before):
        raise ValueError('Expected paired, unique speed measurements')
    result = dict(pairs=len(before))
    for mode, group in groups.items():
        stats = result[mode] = {k:distribution([r[k] for r in group.values()]) for k in SUMMARY}
        stats['any_overspeed'] = sum(r['peak_overspeed'] for r in group.values())
        stats['any_near_stop'] = sum((r['near_stop_ms'] or 0.)>0. for r in group.values())
    result['delta'] = {k:distribution([after[i][k]-before[i][k]
                                    if None not in (before[i][k], after[i][k]) else None
                                    for i in before]) for k in SUMMARY}
    return result


def references(out, config):
    report = json.loads((out/'summary.json').read_text())
    if any(report[k] != v for k, v in config.items()):
        raise ValueError('Expected the matching fresh drive audit')
    with (out/'episodes.csv').open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == 'low']
    fresh = {(int(r['case']), r['mode']):r for r in rows}
    low = [audit.metadata(i, s) for i, s in audit.cases() if s[0] == 'low']
    if len(rows) != len(fresh) or set(fresh) != {(m['case'], arm) for m in low for arm in MODES}:
        raise ValueError('Wrong low-speed reference set')
    probe = audit.metadata(audit.PROBE, dict(audit.cases(True))[audit.PROBE])
    if (out/'regression/summary.json').exists():
        report = json.loads((out/'regression/summary.json').read_text())
        history = config | dict(scope='regression', holdout_seed=None)
        if any(report[k] != v for k, v in history.items()):
            raise ValueError('Incompatible regression measurements')
        with (out/'regression/episodes.csv').open(newline='') as f:
            records = [r for r in csv.DictReader(f) if int(r['case']) == audit.PROBE]
        if sorted(r['mode'] for r in records) != sorted(MODES):
            raise ValueError('Missing or duplicate historical probe')
        fresh.update({(audit.PROBE, r['mode']):r for r in records})
        return low+[probe], fresh, None
    # The paired regression may still be running. Check the old arm against the
    # original episodes.csv and both arms against the independent #5180 diagnostic.
    with (audit.ROOT/'episodes.csv').open(newline='') as f:
        archived, = [r for r in csv.DictReader(f) if int(r['case']) == audit.PROBE and r['mode']=='after']
    fresh[audit.PROBE, 'before'] = archived
    for directory in (out, out.parent):
        path = directory/'diagnose5180.json'
        if path.exists():
            check = json.loads(path.read_text())
            if check['case'] == audit.PROBE and all(check[m+'_sha256'] == config[m+'_sha256']
                                                    for m in MODES):
                return low+[probe], fresh, check['original']
    raise ValueError('Run drive_diagnose or the paired regression before this measurement')


def verify_diagnostic(row, reference):
    fields = dict(speed='speed', seed='seed', start='x', active_pass='active', park_pass='park',
                  active_traverse_within_10pct='hit', traverse_mps='actual', bias_pct='bias',
                  speed_std_mps='std', speed_span_mps='span', traverse_rmse_mps='rmse',
                  max_pitch_deg='pitch')
    for k, name in fields.items():
        if row[k] != reference[name]:
            raise ValueError(f"Diagnostic mismatch in #{row['case']} {row['mode']} {k}")


def evaluate(out, weights, jobs):
    config = dict(before_sha256=digest(audit.BASELINE), after_sha256=digest(weights),
                  mujoco=mj.__version__, numpy=np.__version__, scope='fresh', holdout_seed=audit.SEED)
    suite, refs, diagnostic = references(out, config)
    arms = ((audit.BASELINE, 'before'), (weights, 'after'))
    tasks = [(p, meta, m) for meta in suite for p, m in arms]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for row in pool.map(measure, tasks):
            key = row['case'], row['mode']
            if key in refs:
                verify(row, refs[key])
            if row['case'] == audit.PROBE and diagnostic is not None:
                verify_diagnostic(row, diagnostic[row['mode']])
            rows.append(row)
            if len(rows)%40 == 0 or len(rows) == len(tasks):
                print(len(rows), 'of', len(tasks), 'rollouts verified', flush=True)
    if any(digest(p) != config[m+'_sha256'] for p, m in arms):
        raise ValueError('Weights changed during measurement')
    stats = dict(**config, window_m=[1.75, 3.15], sample_ms=2, verified_fields=CHECK,
                 probe_reference='diagnose5180.json' if diagnostic else 'regression/episodes.csv',
                 average='Arithmetic mean of valid per-run measures. Incomplete traversals are blank.',
                 over_pct='Percent of traversal time with v > 1.10 * command.',
                 under_pct='Percent of traversal time with v < 0.90 * command.',
                 excess_mps='Integral of max(v - 1.10 * command, 0) divided by full traversal time.',
                 excess_pct='100 * excess_mps / command.',
                 deficit_mps='Integral of max(0.90 * command - v, 0) divided by full traversal time.',
                 near_stop_ms='Duration with signed v < 0.1 m/s, including reverse motion.',
                 reverse_ms='Duration with signed v < 0 m/s, a subset of near_stop_ms.',
                 low=summarize([r for r in rows if r['split']=='low']),
                 probe5180=summarize([r for r in rows if r['case']==audit.PROBE]))
    write_csv(out/'speed.csv', rows)
    (out/'speed.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')
    for group in ('low', 'probe5180'):
        for mode in MODES:
            s = stats[group][mode]
            print(group, mode, {k:round(s[k]['mean'], 5) for k in SPEED if s[k]['valid']})
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    evaluate(args.audit, args.weights, args.jobs)
