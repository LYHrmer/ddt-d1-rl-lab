"""Paired evaluation of the frozen fusion policy and its recovery controller."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from .d435_run import digest
from .fusion_audit import VECTOR, WEIGHTS, run
from .fusion_policy import FILE as OLD
from .fusion_world import GOAL, HOLDOUT, HORIZON, course

OUTPUT = Path(__file__).parent/'results/recovery/audit.json'
STRESS = tuple(range(28831, 28847))
FRESH = tuple(range(30201, 30233))
TRAINING_LOGS = {'fusion': ('training', 'validation'),
                 'recovery': ('alignment', 'middle', 'middle_validation', 'tall', 'tall_validation')}
# x intervals travelled by the floating base, after both boxes and after the ramp.
EXIT = (9.40, 10.70)
RECOVERY = (13.65, 14.15)
APPROACH = (-1.0, -.45)
DEMOS = {'default': (0, 50, False), '28704_80': (28704, 80, False),
         '28831_70': (28831, 70, False)}


def groups():
    """Layout ids are held fixed when varying only the four riser heights."""
    for name, ids, heights in (('prior', HOLDOUT, (50, 60, 70, 80)),
                               ('stress', STRESS, (50, 60, 70, 80)),
                               ('fresh', FRESH, (70, 80))):
        for mm in heights:
            yield f'{name}_{mm}', [(i, mm, False) for i in ids]
    yield 'overlap_50', [(i, 50, True) for i in STRESS]


def schedule():
    return list(dict.fromkeys([*DEMOS.values(), *(t for _, rows in groups() for t in rows)]))


class Pose:
    """Observe absolute attitude errors during the first pass of two flat segments."""
    def __init__(self):
        self.data = [[], []]
        self.done = [False, False]
        self.heading = []
        self.reached = False

    def __call__(self, s, cmd, audit):
        p = s.p
        x = p.d.qpos[0]
        delta = x-s.world.edges[0][0]
        if delta >= APPROACH[1]:
            self.reached = True
        elif delta >= APPROACH[0] and not self.reached:
            r = p.d.xmat[p.b]
            self.heading.append(math.degrees(math.atan2(r[3], r[0])))
        for i, (start, end) in enumerate((EXIT, RECOVERY)):
            if x >= end:
                self.done[i] = True
            if self.done[i] or x < start:
                continue
            r = p.d.xmat[p.b]
            angles = (math.atan2(r[7], r[8]), math.atan2(-r[6], math.hypot(r[0], r[3])),
                      math.atan2(r[3], r[0]))
            self.data[i].append(tuple(map(math.degrees, angles)))

    def metrics(self):
        out = {}
        for i, prefix in enumerate(('exit_', '')):
            values = self.data[i]
            for j, axis in enumerate(('roll', 'pitch', 'yaw')):
                rms = (math.sqrt(sum(row[j]**2 for row in values)/len(values))
                       if self.done[i] and values else None)
                out[prefix+axis+'_rmse_deg'] = rms
        a = self.heading if self.reached else []
        out['approach_abs_yaw_deg'] = sum(map(abs, a))/len(a) if a else None
        out['approach_peak_yaw_deg'] = max(map(abs, a), default=None)
        out['approach_last_yaw_deg'] = a[-1] if a else None
        return out


def compact(r, pose, mm, overlap):
    keep = ('seed', 'passed', 'active_pass', 'supported_pass', 'terminal', 'hit', 'clean',
            'crossed', 'active', 'elapsed_s', 'x_m', 'y_m', 'peak_roll_deg', 'peak_pitch_deg',
            'peak_vx_mps', 'cruise_mps', 'first_seen_vx_mps', 'box_mps', 'traverse_mps',
            'min_gap_mm', 'sustained_ms')
    row = {key: r[key] for key in keep}
    # Pair with geometry, not only with the RNG seed.
    world = json.dumps([r['profile'], r['boxes']], sort_keys=True).encode()
    row.update(rise_m=mm/1000, overlap=overlap, layout_sha256=hashlib.sha256(world).hexdigest(),
               **pose.metrics())
    row['active_by_step'] = [int(bool(s['crossed'] and s['active'])) for s in r['risers']]
    row['crossed_by_step'] = [s['crossed'] for s in r['risers']]
    for end in ('front', 'rear'):
        for attr in ('edge_mm', 'upward_impulse_ns', 'command_air_ms'):
            key = end+'_'+attr
            row[key] = [s[key] for s in r['risers']]
    return row


def trial(task):
    (seed, mm, overlap), old = task
    pose = Pose()
    result = run(seed, world=course(seed, rise=mm/1000, overlap=overlap),
                 baseline=old, callback=pose)
    return compact(result, pose, mm, overlap)


def fingerprints(old):
    files = dict(fusion=OLD, vector=VECTOR, terrain=WEIGHTS)
    if not old:
        from .recovery_policy import FILE
        files['recovery'] = FILE
    return {key+'_sha256': digest(path) for key, path in files.items()}


def collect(old, jobs):
    policy = fingerprints(old)
    start = perf_counter()
    tasks = [(t, old) for t in schedule()]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, row in enumerate(pool.map(trial, tasks), 1):
            rows.append(row)
            if i <= 3 or i % 16 == 0 or i == len(tasks):
                print('old' if old else 'new', i, '/', len(tasks), row['seed'],
                      row['rise_m'], row['terminal'], row['active'], flush=True)
    if policy != fingerprints(old):
        raise ValueError('Policy changed during evaluation')
    return dict(policy=policy, baseline=old, jobs=jobs, elapsed_s=perf_counter()-start, rows=rows)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False)+'\n')


def mean(values):
    valid = [v for v in values if v is not None]
    return sum(valid)/len(valid) if valid else None


def summary(rows):
    """Use all runs for failures and approach, successful climbs for stair loads."""
    passed = [r for r in rows if r['passed']]
    failures = [r for r in rows if not r['passed']]
    result = dict(
        trials=len(rows), passed=len(passed), active_pass=sum(r['active_pass'] for r in rows),
        supported_pass=sum(r['supported_pass'] for r in rows),
        collisions=sum(r['hit'] for r in rows),
        timeouts=sum(r['terminal']=='timeout' for r in rows),
        falls=sum(r['terminal']=='fallen' for r in rows),
        failed_seeds=[r['seed'] for r in failures],
        passed_inactive_seeds=[r['seed'] for r in passed if not r['active_pass']],
        active_by_step=[sum(r['active_by_step'][i] for r in rows) for i in range(4)],
        crossed_by_step=[sum(r['crossed_by_step'][i] for r in rows) for i in range(4)],
        mean_active_steps=mean(r['active'] for r in rows),
        mean_time_s=mean(r['elapsed_s'] for r in passed),
        mean_traverse_mps=mean(r['traverse_mps'] for r in passed),
        mean_box_mps=[mean(r['box_mps'][i] for r in rows) for i in range(2)],
        min_gap_mm=min((g for r in rows for g in r['min_gap_mm'] if g is not None), default=None),
        approach_n=sum(r['approach_abs_yaw_deg'] is not None for r in rows))
    for k in ('peak_pitch_deg', 'peak_roll_deg', 'peak_vx_mps', 'first_seen_vx_mps',
              'cruise_mps', 'approach_abs_yaw_deg', 'approach_peak_yaw_deg',
              'exit_pitch_rmse_deg', 'exit_roll_rmse_deg', 'exit_yaw_rmse_deg',
              'pitch_rmse_deg', 'roll_rmse_deg', 'yaw_rmse_deg'):
        result['mean_'+k] = mean(r[k] for r in rows)
    for axle in ('front', 'rear'):
        edge = axle+'_edge_mm'
        impulse = axle+'_upward_impulse_ns'
        result['min_'+edge] = min((v for r in passed for v in r[edge]), default=None)
        result['mean_'+edge] = [mean(r[edge][i] for r in passed) for i in range(4)]
        result['mean_'+impulse] = mean(sum(r[impulse]) for r in passed)
    return result


def compare(pairs):
    common = [p for p in pairs if p['old']['passed'] and p['new']['passed']]
    stats = {}
    for arm in ('old', 'new'):
        stats[arm] = summary([p[arm] for p in pairs])
    for metric in ('passed', 'active_pass'):
        for name, a, b in (('gained', 'new', 'old'), ('lost', 'old', 'new')):
            stats[name+'_'+metric] = [p[a]['seed'] for p in pairs if p[a][metric] and not p[b][metric]]
    # Compare loads on exactly the same set of successful climbs.
    paired = dict(trials=len(common))
    for arm in ('old', 'new'):
        rows = [p[arm] for p in common]
        paired[arm] = dict(mean_time_s=mean(r['elapsed_s'] for r in rows),
                           mean_traverse_mps=mean(r['traverse_mps'] for r in rows),
                           mean_peak_pitch_deg=mean(r['peak_pitch_deg'] for r in rows),
                           mean_peak_roll_deg=mean(r['peak_roll_deg'] for r in rows))
        for axle in ('front', 'rear'):
            key = axle+'_upward_impulse_ns'
            paired[arm]['mean_'+key] = mean(sum(r[key]) for r in rows)
    stats['both_passed'] = paired
    return stats


def validate(batch, old):
    if batch['baseline'] != old or batch['policy'] != fingerprints(old):
        raise ValueError('Wrong controller or stale checkpoint')
    expected = schedule()
    if len(batch['rows']) != len(expected):
        raise ValueError('Incomplete evaluation batch')
    for task, row in zip(expected, batch['rows'], strict=True):
        seed, mm, overlap = task
        if (row['seed'], row['rise_m'], row['overlap']) != (seed, mm/1000, overlap):
            raise ValueError('Missing or reordered evaluation layout')


def check_layouts(folders):
    """Audit recorded training and selection layouts, including reused hard cases."""
    log = {}
    for name, folder in folders.items():
        for label in TRAINING_LOGS[name]:
            path = folder/(label+'.csv')
            if not path.exists():
                continue
            with path.open(newline='') as f:
                reader = csv.DictReader(f)
                if 'layout' not in (reader.fieldnames or []):
                    raise ValueError(f'No layout column in {path}')
                layouts = {int(r['layout']) for r in reader}
            if layouts.intersection(FRESH):
                raise ValueError(f'Independent layout used in {path}')
            log[f'{name}/{path.name}'] = dict(layouts=len(layouts),
                prior=sorted(layouts.intersection(HOLDOUT)),
                stress=sorted(layouts.intersection(STRESS)), fresh=[])
    return log


def report(old, new):
    from .recovery_policy import FILE
    validate(old, True)
    validate(new, False)
    pairs = {}
    for task, a, b in zip(schedule(), old['rows'], new['rows'], strict=True):
        if a['layout_sha256'] != b['layout_sha256']:
            raise ValueError('Unmatched physical layouts')
        pairs[task] = dict(old=a, new=b)
    cases = {}
    for name, tasks in groups():
        episodes = [pairs[t] for t in tasks]
        stats = compare(episodes)
        print(name, *(f"{stats[k]['passed']}/{stats[k]['active_pass']}" for k in ('old', 'new')),
              flush=True)
        cases[name] = dict(summary=stats, episodes=episodes)
    return dict(**new['policy'], episodes_per_arm=len(pairs),
                layout_overlap=check_layouts(dict(fusion=OLD.parent, recovery=FILE.parent)),
                jobs=[old['jobs'], new['jobs']], elapsed_s=[old['elapsed_s'], new['elapsed_s']],
                goal_m=GOAL, timeout_s=HORIZON, request_mps=2.2, pose_hz=50,
                exit_x_m=EXIT, recovery_x_m=RECOVERY, approach_relative_to_first_edge_m=APPROACH,
                demo={label: pairs[task] for label, task in DEMOS.items()}, cases=cases)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', nargs='?', type=Path, default=OUTPUT)
    p.add_argument('--jobs', type=int, choices=range(1, 9), default=4)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--save-old', type=Path, help='Evaluate the baseline only and cache it here')
    group.add_argument('--reuse-old', type=Path, help='Use the cached baseline for the comparison')
    args = p.parse_args()
    old = json.loads(args.reuse_old.read_text()) if args.reuse_old else collect(True, args.jobs)
    validate(old, True)
    if args.save_old:
        save(args.save_old, old)
    else:
        save(args.path, report(old, collect(False, args.jobs)))


if __name__ == '__main__':
    main()
