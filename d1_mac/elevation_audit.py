"""Evaluate drive, map detection alone and learned elevation feedback on identical approaches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import advance_audit as advance, balance_audit as balance, drive_audit as drive
from . import smooth_audit as smooth
from .balance_load import LOADS
from .clear_audit import distribution
from .d435_run import digest
from .drive_speed import SPEED, SpeedAudit
from .drive_train import DriveAudit
from .mixed import course, episode, START, DT
from .mixed_audit import MixedAudit
from .mixed_eval import write_csv
from .pace_run import run_episode
from .timing import TimingDriver
from .timing_eval import Recorder

BASELINE = Path(__file__).parent/'results/drive/drive.npz'
SEED = 261506
PROBES = (5180, 4706, 5453, 3353)
BANDS = (*smooth.BANDS, ('focus', .607, .620))
ROUTES = ('flat', 'plain', 'mixed', 'single')
EXTRAS = ('front3_jx_ns', 'rear2_accumulated_ns', 'rear2_contact_ms',
          *advance.DISTANCES, *LOADS, *SPEED)
CHECK_FIELDS = (*advance.FIELDS, *drive.MEASURES, *drive.FLAGS)
metadata = drive.metadata


def cases(history=False):
    """Independent speed and start strata, with published historical probes kept separate."""
    if history:
        historical = dict(drive.cases(True))
        for i in PROBES:
            yield i, ('history', *historical[i][1:])
        return
    rng = np.random.default_rng(SEED)
    i, n = 5974, 8
    for label, lo, hi in BANDS:
        near, far = (1.86, 1.92) if label == 'focus' else (1.65, 2.35)
        for seed in (41, 42, 43):
            speeds = lo+(hi-lo)*(np.arange(n)+rng.random(n))/n
            distances = near+(far-near)*(rng.permutation(n)+rng.random(n))/n
            for speed, distance in zip(speeds, distances):
                yield i, (label, float(speed), 0., seed, 2.-float(distance))
                i += 1


def routes():
    """Three straight-line approaches per additional route, with a fixed brake schedule."""
    for kind in ROUTES:
        for i, (speed, start, offset) in enumerate(((.50, -.073, -.17), (.61, 0., 0.), (.78, .083, .19))):
            long_route = kind in ('plain', 'mixed')
            travel = 8.5 if long_route else 5.
            yield dict(kind=kind, layout=203+i, seed=41+i, speed=speed, start=start,
                       grade_deg=3.5+.5*i if long_route else 0.,
                       offset=offset if kind in ('mixed', 'single') else 0.,
                       drive_m=travel, brake_tick=START+round(travel/speed/DT))


class RouteRecorder(Recorder):
    """Separate small steering corrections from the commanded flexion threshold."""
    def __init__(self, driver, mode):
        super().__init__(driver, mode)
        self.knee_retract = self.knee_correction = self.wheel_correction = 0.

    def step(self, tick, *args):
        wheel, delta, edges = super().step(tick, *args)
        self.knee_retract = max(self.knee_retract, -float(delta[1]), -float(delta[4]))
        correction = getattr(self.driver.lift, 'correction', None)
        if correction is not None:
            self.knee_correction = max(self.knee_correction, abs(float(correction[1])),
                                       abs(float(correction[4])))
            self.wheel_correction = max(self.wheel_correction, abs(float(correction[2])),
                                        abs(float(correction[5])))
        return wheel, delta, edges


def run_route(task):
    path, mode, meta = task
    world = course(meta['kind'], seed=meta['layout'], grade=meta['grade_deg'],
                   offset=meta['offset'], d435=True)
    driver = RouteRecorder(TimingDriver(meta['seed'], path, d435=True), mode)
    row, detail, _ = episode(world, driver, meta['speed'], meta['brake_tick'],
                             meta['start'], audit_type=MixedAudit)
    driver.annotate(row, detail)
    lift = int(bool(row['front_flex_count'] or row['rear_flex_count']))
    row.update(meta, mode=mode, risers=len(detail), lifted=lift,
               traveled_m=row['x_end']-meta['start'], knee_retract_rad=driver.knee_retract,
               knee_residual_rad=driver.knee_correction, wheel_residual_rad_s=driver.wheel_correction)
    if not detail:
        # The four-wheel lift score has no physical meaning on zero-riser routes.
        row.update(active_pass=None, false_lift=lift)
    else:
        row['false_lift'] = None
    return row, [dict(**meta, mode=mode, **s) for s in detail]


def route_summary(episodes, modes):
    result = {}
    for kind in ROUTES:
        group = result[kind] = {}
        for mode in modes:
            rows = [r for r in episodes if r['kind'] == kind and r['mode'] == mode]
            s = group[mode] = dict(trials=len(rows))
            for k in ('clean', 'complete', 'park_pass', 'lifted', 'steps_passed',
                      'steps_active', 'active_pass', 'false_lift'):
                values = [r[k] for r in rows]
                s[k] = sum(values) if None not in values else None
            for k in ('traveled_m', 'max_pitch_deg', 'max_roll_deg', 'knee_retract_rad',
                      'knee_residual_rad', 'wheel_residual_rad_s'):
                s[k] = distribution([r[k] for r in rows])
    return result


def map_weights(source, dest):
    """Keep the elevation key to activate the same terrain detector in both arms."""
    if source.resolve() == dest.resolve():
        raise ValueError('Map control must not overwrite the learned weights')
    with np.load(source, allow_pickle=False) as f:
        arrays = dict(f)
    if 'elevation' not in arrays or not np.isfinite(arrays['elevation']).all():
        raise ValueError('Expected finite elevation feedback weights')
    arrays['elevation'] = np.zeros_like(arrays['elevation'])
    np.savez(dest, **arrays)
    return dest


class StairAudit(DriveAudit, SpeedAudit):
    """Compose existing observers without giving any scoring signals to the controller."""


def measure(task):
    path, mode, meta = task
    row, steps, _ = run_episode(path, meta['seed'], meta['speed'], meta['start'],
                                audit_type=StairAudit)
    row.pop('xs')
    movement = advance.progress(row.pop('positions'), steps[1])
    row.update(meta, mode=mode)
    smooth.annotate(row, steps)
    row.update(balance.support(row))
    row.update(drive.speed_metrics(row))
    # Leave crossing-dependent measurements blank on stalls, and also retain
    # the actual pre-crossing exposures accumulated until crossing or timeout.
    row.update(rear2_accumulated_ns=steps[1]['rear_upward_impulse_ns'],
               rear2_contact_ms=steps[1]['rear_precontact_ms'])
    row.update({k:movement[k] for k in advance.DISTANCES})
    return row, [dict(**meta, mode=mode, **s) for s in steps], dict(**meta, mode=mode, **movement)


def paired(meta, before, after):
    pair = meta.copy()
    for name, row in (('before', before), ('after', after)):
        if any(row[k] != v for k, v in meta.items()):
            raise ValueError(f"Mismatched {name} approach for #{meta['case']}")
        pair.update({name+'_'+k:row[k] for k in (*CHECK_FIELDS, *EXTRAS)})
    smooth.differences(pair)
    for k in (*drive.MEASURES, *EXTRAS):
        left, right = before[k], after[k]
        pair['delta_'+k] = None if None in (left, right) else right-left
    pair['both_active_within_5pct'] = before['active_traverse_within_5pct']*after['active_traverse_within_5pct']
    return pair


def check_history(results):
    folder = BASELINE.parent/'regression'
    release = json.loads((folder/'summary.json').read_text())
    if release['after_sha256'] != digest(BASELINE):
        raise ValueError('Unexpected drive baseline for historical replay')
    for filename, index in (('episodes.csv', 0), ('risers.csv', 1)):
        checked = set()
        for r in smooth._records(folder/filename):
            i = r['case']
            if i not in PROBES:
                continue
            actual = results[i, 'before'][index]
            if index:
                actual = actual[r['step']-1]
            for k, v in r.items():
                if k not in ('mode', 'source') and actual[k] != v:
                    raise ValueError(f'Historical mismatch in #{i} {filename} {k}')
            key = i, r.get('step')
            if key in checked:
                raise ValueError(f'Duplicate historical record for {key}')
            checked.add(key)
        if len(checked) != len(PROBES)*(4 if index else 1):
            raise ValueError(f'Incomplete historical check in {filename}')


def summarize(pairs, map_pairs=None, feedback=None):
    """Report all arms. Primary deltas are full elevation minus frozen drive."""
    stats = drive.summarize(pairs)
    for mode in ('before', 'after', 'delta'):
        for k in EXTRAS:
            stats[mode][k] = distribution([p[mode+'_'+k] for p in pairs])
    if map_pairs is not None:
        stats['map'] = drive.summarize(map_pairs)['after']
        for k in EXTRAS:
            stats['map'][k] = distribution([p['after_'+k] for p in map_pairs])
        stats['ablation'] = {}
        for stage, group in (('map_minus_before', map_pairs), ('after_minus_map', feedback)):
            effects = {}
            for k in ('active_pass', 'park_pass', 'active_traverse_within_10pct',
                      'active_traverse_within_5pct', 'rear23_free'):
                change = [p['after_'+k]-p['before_'+k] for p in group]
                effects[k] = dict(gained=change.count(1), lost=change.count(-1))
            for k in ('abs_bias_pct', 'max_pitch_deg', 'speed_std_mps', 'rear_upward_impulse_ns',
                      'rear23_min_edge_mm', 'rear2_accumulated_ns', 'rear2_wheel_dx180_mm'):
                effects[k] = distribution([p['delta_'+k] for p in group])
            stats['ablation'][stage] = effects
    return stats


def audit(out, weights, jobs, *, ablation=True):
    out.mkdir(parents=True, exist_ok=True)
    arms = {'before':BASELINE}
    with np.load(weights, allow_pickle=False) as model, np.load(BASELINE, allow_pickle=False) as base:
        if 'elevation' not in model or not np.isfinite(model['elevation']).all():
            raise ValueError('Expected learned elevation weights')
        changed = [k for k in base if k != 'schema' and
                   (k not in model or not np.array_equal(base[k], model[k]))]
    if ablation:
        arms['map'] = map_weights(weights, out/'map.npz')
    arms['after'] = weights
    hashes = {m+'_sha256':digest(p) for m, p in arms.items()}
    suite = [metadata(*case) for history in (False, True) for case in cases(history)]
    results, route_rows, route_steps = {}, [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [(path, mode, meta) for meta in suite for mode, path in arms.items()]
        for entry in pool.map(measure, tasks):
            row = entry[0]
            results[row['case'], row['mode']] = entry
            if len(results)%(8*len(arms)) == 0 or len(results) == len(tasks):
                print(f'{len(results)}/{len(tasks)} stair rollouts', flush=True)
        if len(results) != len(tasks):
            raise ValueError('Duplicate case IDs')
        check_history(results)
        tasks = [(path, mode, meta) for meta in routes() for mode, path in arms.items()]
        for row, steps in pool.map(run_route, tasks):
            route_rows.append(row)
            route_steps.extend(steps)
    if any(digest(p) != hashes[m+'_sha256'] for m, p in arms.items()):
        raise RuntimeError('Policy changed during evaluation')
    episodes = [r[0] for r in results.values()]
    write_csv(out/'episodes.csv', episodes)
    write_csv(out/'risers.csv', [s for r in results.values() for s in r[1]])
    write_csv(out/'progress.csv', [r[2] for r in results.values()])
    write_csv(out/'routes.csv', route_rows)
    write_csv(out/'route_risers.csv', route_steps)
    with (out/'failures.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(r for r in episodes if not r['active_traverse_within_10pct'])
    contrasts = {'pairs':('before', 'after')}
    if ablation:
        contrasts.update(map_pairs=('before','map'), feedback_pairs=('map','after'))
    tables = {}
    for name, (left, right) in contrasts.items():
        table = [paired(meta, results[meta['case'], left][0], results[meta['case'], right][0])
                 for meta in suite]
        write_csv(out/(name+'.csv'), table)
        tables[name] = table
    report = dict(**hashes, modes=list(arms), contrasts=contrasts, changed_base_fields=changed,
                  holdout_seed=SEED, mujoco=mj.__version__, numpy=np.__version__, bands=BANDS,
                  history_ids=PROBES, history_rechecked=True, routes=route_summary(route_rows, arms),
                  false_lift='On flat and plain only. Either knee commanded below -0.05 rad.',
                  route_amplitudes='Per-run peaks. Residuals are absolute changes from the learned branch.',
                  stairs_distance_m=dict(regular=[1.65,2.35], focus=[1.86,1.92]))
    groups = {k:{m['case'] for m in suite if m['source']==k} for k, *_ in BANDS}
    groups['all'] = set.union(*groups.values())
    groups['balanced'] = groups['all'] - groups['focus']
    groups['history'] = set(PROBES)
    for label, ids in groups.items():
        subsets = [[p for p in table if p['case'] in ids] for table in tables.values()]
        stats = report[label] = summarize(*subsets)
        print(label, stats['trials'], 'approaches', *(f"{m} {stats[m]['active_traverse_within_10pct']}"
              for m in arms), flush=True)
    probe_keys = ('speed', 'distance_m', 'seed', 'steps_passed', 'steps_active', 'active_pass',
                  'park_pass', 'active_traverse_within_10pct', 'traverse_mps', 'bias_pct',
                  'front3_jx_ns', 'rear2_accumulated_ns', 'rear2_contact_ms', 'rear2_edge_mm',
                  'max_pitch_deg', 'speed_std_mps', 'near_stop_ms', *advance.DISTANCES)
    report['probes'] = {str(i):{m:{k:results[i, m][0][k] for k in probe_keys} for m in arms}
                        for i in PROBES}
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--no-ablation', action='store_true',
                        help='Skip the map-only control and compare the two policies directly')
    args = parser.parse_args()
    audit(args.out, args.weights, args.jobs, ablation=not args.no_ablation)
