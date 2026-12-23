"""Full wheel support over the 1.40 m speed window on the paired low-speed suite.

Integrate the positive world-z component at every wheel/terrain contact.
This includes normal driving and landing on the treads, unlike the separate
full-episode riser audit which stops at each wheel's first edge crossing.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from . import balance_audit as audit
from .clear_audit import distribution
from .d435_run import digest
from .mixed_eval import write_csv
from .pace_run import run_episode
from .smooth_audit import annotate
from .split_audit import SupportAudit, vertical_force

WHEELS = ('fl', 'fr', 'rl', 'rr')
CHECK = ('active_pass', 'park_pass', 'active_traverse_within_10pct', 'traverse_s',
         'traverse_mps', 'speed_std_mps', 'speed_span_mps', 'max_pitch_deg', 'max_roll_deg',
         audit.FRONT, audit.REAR, audit.TOTAL, 'total_impulse_ns',
         *(f'{a}{i}_upward_impulse_ns' for a in ('front', 'rear') for i in range(1, 5)))
LOADS = ('front_load_ns', 'rear_load_ns', 'total_load_ns', 'front_pct', 'gap_ns',
         'gap_pct', 'instant_gap_ns', 'instant_gap_pct', 'ground_ns', 'platform_ns',
         *(f'{wheel}_ns' for wheel in WHEELS))


def overlap(tick, times):
    """Use the first forward crossing times interpolated by PaceAudit."""
    if not times or times[0] is None:
        return 0.
    left = max(.002*tick, times[0])
    right = .002*(tick+1)
    if len(times) == 4:
        right = min(right, times[3])
    return max(0., right-left)


def totals(wheels, ground, instant_gap):
    front, rear = sum(wheels[:2]), sum(wheels[2:])
    total = front + rear
    if total <= 0:
        raise ValueError('No load in a completed window')
    return dict(front_load_ns=front, rear_load_ns=rear, total_load_ns=total,
                front_pct=100.*front/total, gap_ns=abs(front-rear),
                gap_pct=100.*abs(front-rear)/total, instant_gap_ns=instant_gap,
                instant_gap_pct=100.*instant_gap/total, ground_ns=ground,
                platform_ns=total-ground, **{k+'_ns':v for k,v in zip(WHEELS, wheels)})


class LoadAudit(SupportAudit):
    def __init__(self, *args):
        super().__init__(*args)
        self.loads = [0.]*4
        self.duration = self.ground = self.instant_gap = 0.

    def record(self, p, action):
        tick = self.count
        super().record(p, action)
        dt = overlap(tick, self.times)
        if not dt:
            return
        self.duration += dt
        forces = [0.]*4
        for i, contact in enumerate(p.d.contact):
            if contact.efc_address < 0:
                continue
            wheel, surface = int(contact.geom1), int(contact.geom2)
            if wheel in self.terrain:
                wheel, surface = surface, wheel
            if wheel not in self.wheels or surface not in self.terrain:
                continue
            mj.mj_contactForce(p.m, p.d, i, self.force)
            fz = max(0., vertical_force(contact, self.force, wheel))
            forces[self.wheels[wheel]] += fz
            if surface not in self.platforms:
                self.ground += fz*dt
        for i, fz in enumerate(forces):
            self.loads[i] += fz*dt
        self.instant_gap += abs(forces[0]+forces[1]-forces[2]-forces[3])*dt

    def metrics(self, p, term):
        row = super().metrics(p, term)
        if row['traverse_s'] is None:
            return row | dict.fromkeys(LOADS)
        if not math.isclose(self.duration, row['traverse_s'], abs_tol=1.e-10):
            raise ValueError('Support and speed windows disagree')
        return row | totals(self.loads, self.ground, self.instant_gap)


def measure(task):
    weights, meta, mode = task
    row, steps, _ = run_episode(weights, meta['seed'], meta['speed'], meta['start'],
                                audit_type=LoadAudit)
    annotate(row, steps)
    return dict(**meta, mode=mode, **{k:row[k] for k in (*CHECK, *LOADS)})


def verify(row, reference):
    for key in (*CHECK, 'speed', 'seed', 'start', 'case', 'offset', 'distance_m'):
        actual = row[key]
        value = reference[key]
        if (None if value == '' else float(value)) != actual:
            raise ValueError(f"Replay mismatch in #{row['case']} {row['mode']} {key}")


def summarize(rows):
    by_mode = {mode:{r['case']:r for r in rows if r['mode']==mode}
               for mode in ('before', 'after')}
    before, after = by_mode.values()
    if before.keys() != after.keys() or len(rows) != 2*len(before):
        raise ValueError('Expected a single measurement from each arm per case')
    result = {mode:{k:distribution([r[k] for r in group.values()]) for k in LOADS}
              for mode,group in by_mode.items()}
    result['delta'] = {k:distribution([after[i][k]-before[i][k] if None not in
                                      (before[i][k], after[i][k]) else None for i in before])
                       for k in LOADS}
    return result


def evaluate(out, weights, jobs, *, protocol=audit):
    hashes = dict(before_sha256=digest(protocol.BASELINE), after_sha256=digest(weights))
    config = hashes | dict(scope='fresh', holdout_seed=protocol.SEED,
                           mujoco=mj.__version__, numpy=np.__version__)
    report = json.loads((out/'summary.json').read_text())
    if any(report[k]!=v for k,v in config.items()):
        raise ValueError('Expected the matching fresh paired audit')
    with (out/'episodes.csv').open(newline='') as f:
        records = [r for r in csv.DictReader(f) if r['split']=='low']
    reference = {(int(r['case']), r['mode']):r for r in records}
    suite = [protocol.metadata(i,s) for i,s in protocol.cases() if s[0]=='low']
    arms = [(protocol.BASELINE, 'before'), (weights, 'after')]
    tasks = [(p,meta,m) for meta in suite for p,m in arms]
    if len(reference) != len(tasks) or len(records) != len(tasks):
        raise ValueError('Unexpected low-speed audit size')
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for r in pool.map(measure, tasks):
            verify(r, reference[r['case'], r['mode']])
            rows.append(r)
            if len(rows)%40 == 0:
                print(len(rows), 'of', len(tasks), 'rollouts verified', flush=True)
    if digest(protocol.BASELINE)!=hashes['before_sha256'] or digest(weights)!=hashes['after_sha256']:
        raise ValueError('Weights changed during measurement')
    stats = dict(**config, band='low', pairs=len(suite), verified_fields=CHECK,
                 window_m=[1.75,3.15], sample_ms=2,
                 force='Positive world-z force per active wheel contact, including ground and treads.',
                 front_pct='100 * front / total, averaged per completed traverse.',
                 gap_ns='Absolute difference of front and rear impulses in the speed window.',
                 instant_gap_ns='Time integral of the absolute instantaneous axle force difference.',
                 gap_pct='Each gap as percentage of the same traverse total impulse.',
                 edge_measurement='Separate pre-crossing impulse columns cover the whole episode.',
                 **summarize(rows))
    write_csv(out/'load.csv', rows)
    (out/'load.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    for mode in ('before', 'after'):
        print(mode, {k:round(v['mean'],4) for k,v in stats[mode].items() if v['valid']})
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit_dir', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--drive', action='store_true', help='Use the drive audit and balance baseline')
    args = parser.parse_args()
    if args.drive:
        from . import drive_audit as protocol
    else:
        protocol = audit
    evaluate(args.audit_dir, args.weights, args.jobs, protocol=protocol)
