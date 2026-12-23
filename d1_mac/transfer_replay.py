"""Paired #6082 replay with measured 500 Hz impulses and 50 Hz D1 poses.

    python -m d1_mac.transfer_replay OUT --weights PATH
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .robust_replay import HERE, ReplayAudit, cases, collect
from .transfer_trace import BASELINE, CASE, DT, LO, HI, TransferAudit, stats

ARCHIVE = HERE/'results/robust'
SAMPLE_MS = round(DT*1000)


class ReplayLoads(ReplayAudit, TransferAudit):
    """Preserve all-wheel crossing times and the same 500 Hz trace as the report."""


def cumulative(trace, key):
    """A contact integral is available at the end of the physics interval."""
    total = 0.
    samples = []
    for point in trace:
        if point[key] != 0.:
            total += point[key]*DT
            samples.append((point['time_ms']+SAMPLE_MS, total))
    return samples


def analyze(row, steps):
    trace = row.pop('trace')
    rear = steps[1]
    front3 = cumulative(trace, 'front3_fx_n')
    rear2 = cumulative(trace, 'rear2_fz_n')
    for samples, expected in ((front3, row['front3_jx_ns']), (rear2, rear['rear_upward_impulse_ns'])):
        np.testing.assert_allclose(samples[-1][1] if samples else 0., expected, atol=1e-8, rtol=0)
    issue = rear['rear_flex_ms']
    complete = issue is not None and issue+20+180 < SAMPLE_MS*len(trace)
    window = stats(row, steps, trace) if complete else {}
    row.update(rear2_accumulated_ns=rear['rear_upward_impulse_ns'],
               rear2_contact_ms=rear['rear_precontact_ms'],
               front3_first_ms=steps[2]['front_first_ms'],
               impulses=dict(front3=front3, rear2=rear2),
               tread=[[t['front_tread_n'], t['rear_tread_n']] for t in trace if LO <= t['time_ms'] <= HI])
    for key in ('front_tread180_ns', 'rear_tread180_ns', 'no_tread180_ms', 'longest_no_tread180_ms'):
        row[key] = window.get(key)


def approaches():
    """The published case keys are retained. The terrain-only comparison opens first."""
    original = cases(ARCHIVE/'regression.json')
    matched = dict(original['noise'], case=CASE, scenario='terrain')
    specs = {key:dict(matched, scenario=scenario) for key, scenario in
             [('noise', 'terrain'), ('clean', 'clean'), ('local', 'combined')]}
    if specs != original:
        raise ValueError('Expected the matched #6082 regression triplet')
    return specs


def verify_previous(report):
    """Ensure the previous arm replays the actual archived policy and stall."""
    old = json.loads((ARCHIVE/'regression_demo.json').read_text())
    if report['cases'] != old['cases'] or report['before_sha256'] != old['after_sha256']:
        raise ValueError('Unexpected reference policy or approach')
    for key, scene in report['scenes'].items():
        previous = old['scenes'][key]
        before, reference = scene['before'], previous['after']
        if before['ticks'] != reference['ticks'] or not np.array_equal(scene['profile'], previous['profile']):
            raise ValueError(f'Unmatched reference geometry or duration in {key}')
        for field in ('active_pass', 'park_pass', 'steps_passed', 'steps_active',
                      'rear2_flex_ms', 'rear2_edge_ms', 'dropped_ms', 'camera_frames'):
            if before['result'][field] != reference['result'][field]:
                raise ValueError(f'Unmatched {field} in {key}')
        for field in ('front3_jx_ns', 'rear2_dx180_mm', 'rear2_wheel_dx180_mm', 'x_end'):
            np.testing.assert_allclose(before['result'][field], reference['result'][field],
                                       atol=1e-7, rtol=0)
        np.testing.assert_allclose(before['result']['rear2_accumulated_ns'],
                                   reference['risers'][1]['rear_upward_impulse_ns'], atol=1e-7, rtol=0)


def demo(out, weights):
    encoder, report, scenes = collect(weights, BASELINE, approaches(), ReplayLoads, analyze)
    verify_previous(report)
    report['transfer'] = dict(first='noise', before='上轮抗扰策略', after='本轮协同策略',
                              lo_ms=LO, hi_ms=HI, sample_ms=SAMPLE_MS)
    encoder.write(out, report, scenes, 'D1-Transfer.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    args = parser.parse_args()
    demo(args.out, args.weights)
