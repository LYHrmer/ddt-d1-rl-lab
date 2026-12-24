"""251 paired MuJoCo runs for Recovery and Summit, scored from rest."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from time import perf_counter

from . import recovery_audit as previous
from .balance_policy import FILE
from .balance_world import COURSES, course as long_course
from .d435_run import digest
from .fusion_audit import run
from .fusion_world import course


OUTPUT = Path(__file__).parent/'results/summit/audit.json'
INDEPENDENT = tuple(range(32101, 32133))
HISTORICAL = ('prior_80', 'stress_80', 'fresh_80')
KEY_CASES = (30211, 28837, 28704)
# Keep the per-riser measurements, independent of any training reward.
CONTACT = ('front_loaded_ms', 'rear_loaded_ms', 'front_support_ms', 'rear_support_ms')


def groups():
    yield 'default_50', [('fusion', 0, 50, False)]
    for name, cases in previous.groups():
        yield name, [('fusion', *task) for task in cases]
    yield 'independent_80', [('fusion', i, 80, False) for i in INDEPENDENT]
    for name, mm in (('fusion_trail', 80), ('fusion_ridge', 70)):
        yield name, [(name, i, mm, False) for i in (0, *INDEPENDENT[:4])]


def schedule():
    return [t for _, cases in groups() for t in cases]


def policy(new):
    checks = previous.fingerprints(False)
    if new:
        checks['summit_sha256'] = digest(FILE)
    return checks


def measurements(row, details=None, gate=0.):
    r = dict(row, gate_peak=gate)
    # A missing historical field is not zero support. Keep the first axle-load
    # times from 500 Hz contacts distinct from the longest two-wheel support.
    for key in CONTACT:
        r[key] = [s[key] for s in details] if details else [None]*4
    r['transfer_ms'] = [b-a if a is not None and b is not None else None
                        for a,b in zip(r['front_loaded_ms'], r['rear_loaded_ms'], strict=True)]
    return r


def trial(args):
    (name, seed, mm, overlap), new = args
    world = (long_course(name, seed) if name in COURSES else
             course(seed, rise=mm/1000, overlap=overlap))
    observer = previous.Pose()
    strength = 0.

    def record(s, cmd, audit):
        nonlocal strength
        if name not in COURSES:
            observer(s, cmd, audit)
        if new and s.recovery.phases:
            strength = max(strength, max(p[1] for p in s.recovery.phases))

    r = run(seed, world=world, balance=new, callback=record)
    base = previous.compact(r, observer, mm, overlap)
    return measurements(base, r['risers'], strength)


def collect(new, jobs):
    checks = policy(new)
    started = perf_counter()
    tasks = schedule()
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, r in enumerate(pool.map(trial, [(t,new) for t in tasks]), 1):
            rows.append(r)
            if i%16==0 or i==len(tasks):
                print('Summit' if new else 'Recovery', i, '/', len(tasks),
                      r['seed'], r['terminal'], r['active'], flush=True)
    if policy(new) != checks:
        raise ValueError('Weights changed during evaluation')
    return dict(policy=checks, jobs=jobs, elapsed_s=perf_counter()-started, rows=rows)


def validate(batch, new):
    if batch['policy'] != policy(new):
        raise ValueError('Mismatched controller weights')
    for (name, seed, mm, overlap), r in zip(schedule(), batch['rows'], strict=True):
        if (seed, mm/1000, overlap) != (r['seed'], r['rise_m'], r['overlap']):
            raise ValueError(f'Missing or reordered episode in {name}')
        if len(r['box_mps']) != (3 if name=='fusion_ridge' else 2):
            raise ValueError('Expected measurements for every barrier')


def baseline_cache(recovery, independent, long, extra):
    """Re-use Recovery results, backfilling missing 80 mm support from replays."""
    old = policy(False)
    if extra['policy'] != old or any(recovery[k]!=v for k,v in old.items()):
        raise ValueError('Old policy hash mismatch')
    short = [recovery['demo']['default']['new']]
    for key, _ in previous.groups():
        short.extend(pair['new'] for pair in recovery['cases'][key]['episodes'])
    short.extend(independent)
    supplement = {r['compact']['seed']:r for r in extra['rows']}
    if len(supplement)!=96:
        raise ValueError('Missing 80 mm load observations')
    rows = []
    for r in short:
        details = None
        if r['rise_m'] == .08:
            sample = supplement[r['seed']]
            if sample['compact'] != r:
                raise ValueError(f"Recovery replay mismatch for layout {r['seed']}")
            details = sample['risers']
        rows.append(measurements(r, details))
    for name, tasks in groups():
        if name not in COURSES:
            continue
        for task, r in zip(tasks, long[name], strict=True):
            base = previous.compact(r, previous.Pose(), task[2], False)
            rows.append(measurements(base, r['risers']))
    cache = dict(policy=old, rows=rows, elapsed_s=None, jobs=None,
                 replays_80_s=extra['elapsed_s'])
    validate(cache, False)
    return cache


def training_layouts():
    """The three known 80 mm failures are regression cases, not independent tests."""
    records = {}
    for group, folder, labels in (
        ('fusion', previous.OLD.parent, previous.TRAINING_LOGS['fusion']),
        ('recovery', previous.OUTPUT.parent, previous.TRAINING_LOGS['recovery']),
        ('summit', FILE.parent, ('training', 'validation', 'long', 'long_validation')),
    ):
        for label in labels:
            path = folder/(label+'.csv')
            if group == 'summit' and label in ('training', 'validation') and not path.exists():
                # The launcher keeps stage one and stage two in sibling folders.
                path = folder.parent/'fit'/path.name
            if not path.exists():
                continue
            with path.open(newline='') as f:
                ids = {int(r['layout']) for r in csv.DictReader(f)}
            if ids.intersection(INDEPENDENT):
                raise ValueError(f'Independent course used in {path}')
            records[f'{group}/{label}'] = dict(layouts=len(ids),
                key_cases=sorted(ids.intersection(KEY_CASES)), independent=[])
    return records


def changes(pair):
    # Compare every common measurement before rounding the published data.
    a, b = pair['old'], pair['new']
    return any(a[k] != b[k] for k in a if k not in (*CONTACT, 'transfer_ms', 'gate_peak'))


def compare(pairs):
    stats = previous.compare(pairs)
    stats['changed_seeds'] = [p['old']['seed'] for p in pairs if changes(p)]
    for key in ('old','new'):
        arm = stats[key]
        rows = [p[key] for p in pairs]
        passed = [r for r in rows if r['passed']]
        gap = [r['transfer_ms'][-1] for r in passed if r['transfer_ms'][-1] is not None]
        barriers = range(len(rows[0]['box_mps']))
        arm['mean_box_mps'] = [previous.mean(r['box_mps'][i] for r in rows) for i in barriers]
        arm['gated'] = sum(r['gate_peak']>0. for r in rows)
        arm['last_rear_active'] = sum(r['crossed_by_step'][-1] and
                                      r['rear_command_air_ms'][-1]>=20 for r in rows)
        arm['min_last_rear_air_ms'] = min((r['rear_command_air_ms'][-1] for r in passed), default=None)
        arm['mean_last_rear_air_ms'] = previous.mean(r['rear_command_air_ms'][-1] for r in passed)
        arm['last_transfer_trials'] = len(gap)
        arm['mean_last_transfer_ms'] = previous.mean(gap)
        for field in ('transfer_ms', 'front_support_ms', 'rear_support_ms',
                      'front_upward_impulse_ns', 'rear_upward_impulse_ns'):
            arm['step_mean_'+field] = [previous.mean(r[field][i] for r in passed) for i in range(4)]
    return stats


def compact_pair(pair):
    keep = ('seed', 'rise_m', 'overlap', 'layout_sha256', 'terminal', 'passed', 'active_pass',
            'supported_pass', 'active', 'crossed', 'active_by_step', 'elapsed_s', 'x_m',
            'peak_pitch_deg', 'peak_roll_deg', 'cruise_mps', 'box_mps', 'traverse_mps',
            'min_gap_mm', 'sustained_ms', 'gate_peak', 'front_edge_mm', 'rear_edge_mm',
            'front_command_air_ms', 'rear_command_air_ms', 'front_upward_impulse_ns',
            'rear_upward_impulse_ns', *CONTACT, 'transfer_ms')
    return {arm: {k:r[k] for k in keep} for arm,r in pair.items()}


def rounded(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return obj


def report(old, new):
    validate(old, False)
    validate(new, True)
    pairs = {}
    for task,a,b in zip(schedule(), old['rows'], new['rows'], strict=True):
        if a['layout_sha256'] != b['layout_sha256']:
            raise ValueError(f'Different geometry in {task}')
        pairs[task] = dict(old=a, new=b)
    cases = {}
    historical = []
    for name, tasks in groups():
        rows = [pairs[t] for t in tasks]
        stats = compare(rows)
        if name in HISTORICAL:
            historical.extend(rows)
        cases[name] = dict(summary=stats, episodes=[compact_pair(p) for p in rows])
        print(name, *(f"{stats[k]['passed']}/{stats[k]['active_pass']}" for k in ('old', 'new')),
              'changed', len(stats['changed_seeds']), 'gate', stats['new']['gated'], flush=True)
    demos = {f'{i}_80': compact_pair(pairs['fusion',i,80,False]) for i in KEY_CASES}
    return rounded(dict(**new['policy'], episodes_per_arm=len(pairs),
        jobs=[old['jobs'],new['jobs']], elapsed_s=[old['elapsed_s'],new['elapsed_s']],
        layout_overlap=training_layouts(), request_mps=2.2, physics_hz=500, control_hz=50,
        transfer_ms='rear_loaded_ms - front_loaded_ms, both wheels first loaded on each axle',
        support_ms='longest continuous two-wheel axle support on the tread',
        demo=demos, historical_80=compare(historical), cases=cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', nargs='?', type=Path, default=OUTPUT)
    parser.add_argument('--jobs', type=int, choices=range(1,9), default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--save-old', type=Path, help='Evaluate Recovery only, then save its cache here')
    mode.add_argument('--reuse-old', type=Path, help='Use a saved Recovery cache')
    args = parser.parse_args()
    old = json.loads(args.reuse_old.read_text()) if args.reuse_old else collect(False, args.jobs)
    validate(old, False)
    if args.save_old:
        previous.save(args.save_old, old)
    else:
        previous.save(args.path, report(old, collect(True, args.jobs)))


if __name__=='__main__':
    main()
