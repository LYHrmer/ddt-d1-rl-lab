"""Frozen D1 policies under paired camera disturbances, including the #6350 approach."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import elevation_audit as routes, robust_audit as robust, transfer_audit as prior
from .d435_run import digest
from .mixed_eval import write_csv

ROOT = Path(__file__).parent/'results/transfer'
BASELINE = ROOT/'fit/final.npz'
ARCHIVE = ROOT/'audit'
SEED, ANCHOR = 261816, 6350
BANDS, MODES, HIT = prior.BANDS, prior.MODES, prior.HIT
SCENARIOS = prior.SCENARIOS
LOCAL = ('local_fixed', 'local_random')
HISTORY = dict(prior_clean='clean', prior_terrain='terrain', prior_combined='combined',
               old_combined='old_combined', local_6082='local_combined')
SUITES = (*SCENARIOS, *LOCAL, *HISTORY)
# Rerun every previously incomplete ascent, plus one sample per speed band.
CHECKS = {**{s:(6264, 6300, 6312, ANCHOR) for s in HISTORY if s.startswith('prior_')},
          'old_combined':(6083, 6094, 6118, 6142), 'local_6082':(6376, 6383)}


def cases(suite=None):
    if suite is None:
        for name in SUITES:
            yield from cases(name)
    elif suite in SCENARIOS:
        for spec in robust._independent(SEED, 6410):
            meta = robust._case(suite, *spec, scenario=suite)
            yield dict(meta, sensor_seed=meta['noise_seed'])
    elif suite in LOCAL:
        center = prior.get_case('combined', ANCHOR)
        rng = np.random.default_rng(SEED+1)
        for i in range(50):
            # Only the sensor sequence changes across the two matched local suites.
            meta = robust._case(suite, 6506+i, center['split'],
                                center['speed']+rng.uniform(-.008, .008), center['seed'],
                                center['start']+rng.uniform(-.020, .020),
                                center['noise_seed'], center=ANCHOR, scenario='combined')
            sensor = center['sensor_seed'] if suite == LOCAL[0] else (SEED+1)*1000+i
            yield dict(meta, sensor_seed=sensor)
    elif suite in HISTORY:
        for meta in prior.cases(HISTORY[suite]):
            yield dict(meta, suite=suite)
    else:
        raise ValueError(f'Unknown suite {suite}')


def get_case(suite, case):
    for meta in cases(suite):
        if meta['case'] == int(case):
            return meta
    raise KeyError((suite, case))


def _records(path, specs):
    """Read the transfer release, preserving its separate terrain and sensor seeds."""
    names = {v:k for k,v in HISTORY.items()}
    strings = {'suite', 'split', 'scenario', 'mode', 'missed_steps'}
    with path.open(newline='') as stream:
        for raw in csv.DictReader(stream):
            if raw['mode'] != 'after' or raw['suite'] not in names:
                continue
            key = names[raw['suite']], int(raw['case'])
            row = {k:(v if k in strings or k.endswith('_flex_times_ms') else json.loads(v) if v else None)
                   for k,v in raw.items()}
            row.update(suite=key[0], mode='before')
            for k,v in specs[key].items():
                if row[k] != v:
                    raise ValueError(f'Historical mismatch in {path.name} {key} {k}')
            yield key, row


def archives():
    report = json.loads((ARCHIVE/'summary.json').read_text())
    if report['after_sha256'] != digest(BASELINE):
        raise ValueError('Historical scores belong to other weights')
    specs = {(s,m['case']):m for s in HISTORY for m in cases(s)}
    rows = {k:([],[],[]) for k in specs}
    files = ('episodes.csv', 'risers.csv', 'progress.csv')
    for part, name in enumerate(files):
        for key, record in _records(ARCHIVE/name, specs):
            rows[key][part].append(record)
    saved = {}
    for key, (episodes, steps, progress) in rows.items():
        if (len(episodes),len(steps),len(progress)) != (1,4,1):
            raise ValueError(f'Incomplete or duplicate history {key}')
        robust.validate_geometry(specs[key], steps)
        saved[key] = (episodes[0], steps, progress[0])
    for suite, source in HISTORY.items():
        episodes = [saved[key][0] for key in saved if key[0] == suite]
        published = report[source]
        if (published['trials'] != len(episodes) or
                any(published['after'][k] != sum(r[k] for r in episodes) for k in robust.COUNTS) or
                published['after']['miss_ids'] != [r['case'] for r in episodes if not r[HIT]]):
            raise ValueError(f'Published scores disagree for {source}')
    info = dict(sha256={name:digest(ARCHIVE/name) for name in (*files,'summary.json')},
                mujoco=report['mujoco'], numpy=report['numpy'], verified=len(saved))
    return saved, info


def run_pair(job):
    weights, meta, stored, check = job
    if stored is None or check:
        before = robust.measure((BASELINE, 'before', meta))
        if stored is not None and before != stored:
            raise ValueError(f"Baseline replay differs for {meta['suite']} #{meta['case']}")
    else:
        before = stored
    after = robust.measure((weights, 'after', meta))
    return robust.pair(meta, before[0], after[0]), before, after


def summarize(rows):
    stats = robust.summarize(rows)
    # Include premature termination as well as stalls in the third-riser count.
    for mode in MODES:
        stats[mode]['uncrossed_third_ids'] = [p['case'] for p in rows
                                              if p[mode+'_uncrossed_step'] == 3]
    stats['recovered_ids'] = [p['case'] for p in rows if p['after_'+HIT] and not p['before_'+HIT]]
    stats['lost_ids'] = [p['case'] for p in rows if p['before_'+HIT] and not p['after_'+HIT]]
    return stats


def grouped(pairs):
    result = {}
    for suite in SUITES:
        rows = [p for p in pairs if p['suite'] == suite]
        stats = result[suite] = summarize(rows)
        if suite not in (*LOCAL, 'local_6082'):
            stats['bands'] = {b:summarize([p for p in rows if p['split']==b]) for b,*_ in BANDS}
    return result


def audit(out, weights, jobs, rerun_baseline=False):
    out.mkdir(parents=True, exist_ok=True)
    hashes = dict(before_sha256=digest(BASELINE), after_sha256=digest(weights))
    archive, history = archives()
    if rerun_baseline or history['mujoco']!=mj.__version__ or history['numpy']!=np.__version__:
        archive = {}
    checks = CHECKS if archive else {}
    history.update(reused=len(archive)-sum(map(len,checks.values())), rechecked=checks)
    suite = list(cases())
    tasks = ((weights, m, archive.get((m['suite'],m['case'])), m['case'] in checks.get(m['suite'],()))
             for m in suite)
    pairs, episodes, risers, progress = [], [], [], []
    route_rows, route_steps = [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        route_jobs = [(path, mode, meta) for meta in routes.routes()
                      for path,mode in ((BASELINE,'before'), (weights,'after'))]
        for row, steps in pool.map(routes.run_route, route_jobs):
            route_rows.append(row)
            route_steps.extend(steps)
        print('Basic route checks complete',flush=True)
        for p, before, after in pool.map(run_pair, tasks):
            pairs.append(p)
            for row, steps, movement in (before, after):
                episodes.append(row)
                risers.extend(steps)
                progress.append(movement)
            if len(pairs)%16 == 0 or len(pairs)==len(suite):
                print(f"{len(pairs)}/{len(suite)} pairs, {p['suite']} #{p['case']}", flush=True)
    if digest(BASELINE)!=hashes['before_sha256'] or digest(weights)!=hashes['after_sha256']:
        raise RuntimeError('Policy changed during evaluation')
    for name, rows in [('pairs',pairs), ('episodes',episodes), ('risers',risers), ('progress',progress),
                       ('routes',route_rows), ('route_risers',route_steps)]:
        write_csv(out/(name+'.csv'), rows)
    with (out/'failures.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(r for r in episodes if not r[HIT])
    report = dict(**hashes, holdout_seed=SEED, local_seed=SEED+1, trials=len(suite),
                  mujoco=mj.__version__, numpy=np.__version__, scenarios=SCENARIOS,
                  bands=BANDS, archive=history, anchor=ANCHOR,
                  local='Same #6350 geometry, speed ±0.008 m/s, start ±0.020 m. '
                        'Original sensor seed in local_fixed, fresh sensor seeds in local_random.',
                  means='Main means use only pairs with both arms active, parked and within 10%.',
                  active_only='Per-mode means on that mode’s active and parked runs, regardless of speed.',
                  common_active='Both arms active and parked, regardless of speed.',
                  stalled='Clean simulation with at least one riser not crossed by all four wheels.',
                  uncrossed_third_ids='First unpassed step is the third, including early terminations.',
                  speed_window='First edge minus 0.25 m to last edge plus 0.25 m, using actual treads.',
                  routes=routes.route_summary(route_rows, MODES), **grouped(pairs))
    for label in SUITES:
        group = report[label]
        print(label, group['trials'], 'pairs', 'common', group['shared_hit'],
              *(f"{m} active {group[m]['active_pass']}, hit {group[m][HIT]}, "
                f"stalls {group[m]['stalled']}, missed third {group[m]['uncrossed_third_ids']}"
                for m in MODES), flush=True)
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--rerun-baseline', action='store_true',
                        help='Simulate all baseline cases instead of reusing historical scores')
    args = parser.parse_args()
    audit(args.out, args.weights, args.jobs, args.rerun_baseline)
