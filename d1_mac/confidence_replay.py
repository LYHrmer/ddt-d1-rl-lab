"""Replay the third-step stall of #6350 with synchronized D435 packet loss.

    python -m d1_mac.confidence_replay OUT --weights PATH
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .confidence_trace import BASELINE, CASE, DT, HI, LO, ConfidenceAudit, stats
from .robust_replay import HERE, STEP_MS, ReplayAudit, collect
from .transfer_audit import get_case
from .transfer_replay import cumulative

ARCHIVE = HERE/'results/transfer/audit'
SAMPLE_MS = round(1000*DT)


class ReplayLoads(ReplayAudit, ConfidenceAudit):
    """Retain each axle's last wheel crossing and raw solver samples."""


def plan_records(decisions):
    """Detach the actor's decision log after the simulation is complete."""
    return [dict(ms=int(tick*STEP_MS), uncertainty=float(u),
                 trigger_mm=[float(f*1000), float(r*1000)],
                 gain_pct=[float(gf*7.5), float(gr*7.5)])
            for tick, u, _dx, _dh, f, r, gf, gr in decisions]


def analyze(row, steps):
    if 'decisions' in row:
        row['decisions'] = plan_records(row['decisions'])
    trace = row.pop('trace')
    # A missed third riser can have a measured command but no matched contact.
    # Keep the original unmatched value in steps[2] and log the onset separately.
    row.update(stats(row, steps, trace))
    for key, expected in [('front4_fx_n', row['front4_jx_ns']),
                          ('rear3_fz_n', row['rear3_upward_impulse_ns'])]:
        series = cumulative(trace, key)
        np.testing.assert_allclose(series[-1][1] if series else 0., expected, atol=1.e-8, rtol=0.)
        row.setdefault('impulses', {})[key.split('_')[0]] = series
    row['tread'] = [[p['front_tread_n'], p['rear_tread_n']]
                    for p in trace if LO <= p['time_ms'] <= HI]
    row['target_tread'] = [[p['front4_tread_n'], p['rear3_tread_n']]
                           for p in trace if LO <= p['time_ms'] <= HI]
    if len(row['tread']) != 1+(HI-LO)//SAMPLE_MS or not LO <= row['start_ms'] < row['end_ms'] <= HI:
        raise ValueError('Incomplete #6350 support trace')


def approaches():
    m = get_case('combined', CASE)
    if m['sensor_seed'] != m['noise_seed']:
        raise ValueError('Expected paired geometry and sensor seeds')
    return {key:dict(case=CASE, seed=m['seed'], speed=m['speed'], x=m['start'],
                     scenario=scenario, noise_seed=m['noise_seed'])
            for key, scenario in [('local', 'combined'), ('noise', 'terrain'), ('clean', 'clean')]}


def verify_previous(report):
    """Check that the simulated right lane matches all three archived episodes."""
    summary = json.loads((ARCHIVE/'summary.json').read_text())
    if report['cases'] != approaches() or report['before_sha256'] != summary['after_sha256']:
        raise ValueError('Unexpected reference policy or approach')
    with (ARCHIVE/'episodes.csv').open() as source:
        saved = {r['suite']:r for r in csv.DictReader(source)
                 if r['mode']=='after' and int(r['case'])==CASE}
    for key, spec in report['cases'].items():
        r = saved[spec['scenario']]
        old = report['scenes'][key]['before']['result']
        for name in ('speed', 'start', 'steps_passed', 'steps_active', 'active_pass', 'park_pass',
                     'dropped_frames', 'camera_frames', 'traverse_mps', 'x_end', 'max_pitch_deg',
                     'rear_flex_times_ms', 'front_flex_times_ms'):
            value = r[name] if name.endswith('_times_ms') else float(r[name]) if r[name] else None
            if old[name] != value:
                raise ValueError(f'Mismatched archived {name} in {key}')
    if report['scenes']['local']['before']['result']['uncrossed'] != 3:
        raise ValueError('Failed to reproduce third-step stall')


def demo(out, weights):
    encoder, report, scenes = collect(weights, BASELINE, approaches(), ReplayLoads, analyze)
    verify_previous(report)
    report['transfer'] = dict(first='local', before='上轮策略', after='本轮策略', rear_step=3,
                              lo_ms=LO, hi_ms=HI, sample_ms=SAMPLE_MS)
    encoder.write(out, report, scenes, 'D1-Confidence.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    args = parser.parse_args()
    demo(args.out, args.weights)
