"""Wheel load transfer around the third rear lift of combined case #6350.

The audit reads the 500 Hz solver state after each physics step. It never
supplies an input to the policy. A contact with a riser before crossing and
support on a tread after crossing are recorded separately.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .d435_run import digest
from .mixed_eval import write_csv
from .robust_audit import validate_geometry
from .transfer_audit import get_case
from .timing_eval import DELAY_MS
from .robust_env import run_episode
from .split_audit import vertical_force
from .transfer_trace import DT, TransferAudit, handover, plot

BASELINE = Path(__file__).parent/'results/transfer/fit/final.npz'

CASE = 6350
EDGES = ('front4', 'rear3')


class ConfidenceAudit(TransferAudit):
    rear_step = 3
    targets = EDGES

    def tread_contact(self, ms, c, wheel, j):
        super().tread_contact(ms, c, wheel, j)
        # A wheel can fall back onto its previous tread after a failed lift.
        platform = c.geom2 if c.geom1 == wheel else c.geom1
        if self.platforms[platform] == self.rear_step-j//2:
            self.target_loads[j//2] += max(0., vertical_force(c, self.force, wheel))

    def record(self, p, action):
        self.target_loads = [0., 0.]
        super().record(p, action)
        self.sample.update(front4_tread_n=self.target_loads[0], rear3_tread_n=self.target_loads[1],
                           pitch_deg=float(np.degrees(p.pitch())))

    def metrics(self, p, term):
        return dict(super().metrics(p, term), front4_jx_ns=self.front[self.stairs[3]])


def rear_issue(row, steps):
    """First recorded retraction after rear 2 support, even if rear 3 never touched.

    Recorder only pairs commands to confirmed contact. The reference run never
    reached the third edge, so a missing contact must not erase the command.
    """
    loaded = steps[1]['rear_loaded_ms']
    issue = steps[2]['rear_flex_ms']
    if issue is None and loaded is not None and steps[2]['rear_first_ms'] is None:
        issue = next((t for t in json.loads(row['rear_flex_times_ms'])
                      if loaded <= t+DELAY_MS), None)
    return issue


def stats(row, steps, trace):
    result = handover(row, steps, trace, ConfidenceAudit, rear_issue(row, steps))
    start, end = result['start_ms'], result['end_ms']
    a, b = trace[start//2], trace[end//2]
    window = trace[start//2:end//2]
    result.update(front4_flex_ms=steps[3]['front_flex_ms'], front4_first_ms=steps[3]['front_first_ms'],
                  camera_frames=row['camera_frames'], dropped_frames=row['dropped_frames'])
    result.update(front4_tread180_ns=DT*sum(r['front4_tread_n'] for r in window),
                  rear3_tread180_ns=DT*sum(r['rear3_tread_n'] for r in window),
                  no_target_tread180_ms=2*sum(r['front4_tread_n']+r['rear3_tread_n']==0. for r in window),
                  front4_jx180_ns=DT*sum(r['front4_fx_n'] for r in window),
                  front4_dx180_mm=b['front4_x_mm']-a['front4_x_mm'],
                  rear3_peak_x_mm=max(r['rear3_x_mm'] for r in trace),
                  front4_peak_x_mm=max(r['front4_x_mm'] for r in trace),
                  peak_pitch180_deg=max(abs(r['pitch_deg']) for r in window),
                  reverse180_ms=2*sum(r['vx_mps']<0. for r in window))
    return result


LO, HI = 4100, 5100


def measure(weights, meta, mode):
    row, steps, _ = run_episode(weights, meta['seed'], meta['speed'], meta['start'],
                                audit_type=ConfidenceAudit, scenario=meta['scenario'],
                                noise_seed=meta['noise_seed'], sensor_seed=meta['sensor_seed'])
    validate_geometry(meta, steps)
    trace = row.pop('trace')
    result = stats(row, steps, trace)
    clip = [dict(case=meta['case'], mode=mode, **t,
                 in_dx180=int(result['start_ms'] <= t['time_ms'] < result['end_ms']))
            for t in trace if LO <= t['time_ms'] <= HI]
    if len(clip) != (HI-LO)//2+1 or sum(t["in_dx180"] for t in clip) != 90:
        raise ValueError('Missing #6350 physics samples')
    return result, clip


def diagnose(out, weights):
    meta = get_case('combined', CASE)
    arms = [('before', BASELINE), ('after', weights)]
    report = dict(case=CASE, scenario='combined', meta=meta, sample_ms=2, view_ms=[LO,HI],
                  before_sha256=digest(BASELINE), after_sha256=digest(weights),
                  definition=dict(
                      edge='Per wheel, first crossing only. Signed horizontal and positive vertical force before crossing. Impulses cover the complete episode.',
                      tread='Positive vertical force on a tread after crossing. Same surface orientation, height and normal force thresholds as the passage audit.',
                      no_tread='No tread load on either axle within 180 ms of rear retraction becoming effective. Riser force may still be present.',
                      target='Front support on tread 4 and rear support on tread 3 only. Old treads are excluded.',
                      issue='First recorded rear retraction after rear support on step 2, even if step 3 was never contacted. Window starts 20 ms after issue.',
                      position='Mean wheel-centre x relative to the target leading edge. Positive points forward.',
                      clearance='Lower of the two wheel bottoms relative to the target tread. Official crossing values sample each wheel at its own first crossing.'))
    rows = []
    for mode, path in arms:
        result, clip = measure(path, meta, mode)
        report[mode] = result
        rows.extend(clip)
        print(mode, 'active', result['active_pass'], 'dx180 (mm)', result['rear3_dx180_mm'],
              'front4 Jx (N s)', result['front4_jx_ns'], 'rear3 Jz (N s)',
              result['rear3_upward_impulse_ns'], flush=True)
    if any(digest(p)!=report[m+'_sha256'] for m,p in arms):
        raise ValueError('Policy changed during trace capture')
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'trace6350.csv', rows)
    (out/'trace6350.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    plot(out, report, rows, targets=EDGES, tread_keys=('front4_tread_n', 'rear3_tread_n'),
         tread_note='目标踏面', gap_key='no_target_tread180_ms',
         gap_note='双轴均无目标踏面承重', course='不规则台阶叠加感知扰动', names=('本轮策略','上轮策略'))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    args = parser.parse_args()
    diagnose(args.out, args.weights)
