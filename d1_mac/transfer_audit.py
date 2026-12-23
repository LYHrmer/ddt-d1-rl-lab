"""Matched tests of D1 stair transfer, including an isolated change in tread depth."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import robust_audit as robust, elevation_audit as routes
from .d435_run import digest
from .mixed_eval import write_csv

ROOT = Path(__file__).parent/'results/robust'
BASELINE = ROOT/'fit/final.npz'
ARCHIVE = ROOT/'audit'
SEED = 261706
ANCHOR = 6082
BANDS, MODES = robust.BANDS, robust.MODES
SCENARIOS = ('clean', 'sensor', 'depth', 'terrain', 'combined')
LOCAL = ('local_terrain', 'local_combined')
HISTORY = dict(old_clean='clean', old_terrain='terrain', old_combined='combined',
               grid='grid', jitter='jitter')
SUITES = (*SCENARIOS, *LOCAL, *HISTORY)
HIT = 'active_traverse_within_10pct'
# One approach per speed stratum including the original low-speed failure.
CHECKS = {**{s:(ANCHOR, 6094, 6118, 6142) for s in HISTORY if s.startswith('old_')},
          'grid':(4706, 5453), 'jitter':(6214, 6239)}


def cases(suite=None):
    """Use (suite, case) as the key. Keep all policy inputs paired within a trial."""
    if suite is None:
        for name in SUITES:
            yield from cases(name)
    elif suite in SCENARIOS:
        for spec in robust._independent(SEED, 6264):
            meta = robust._case(suite, *spec, scenario=suite)
            yield dict(meta, sensor_seed=meta['noise_seed'])
    elif suite in LOCAL:
        anchor = robust.get_case('terrain', ANCHOR)
        rng = np.random.default_rng(SEED+1)
        for i in range(50):
            # Vary approaches and sensor errors, holding all seven dimensions fixed.
            meta = robust._case(suite, 6360+i, anchor['split'],
                                anchor['speed']+rng.uniform(-.008, .008), anchor['seed'],
                                anchor['start']+rng.uniform(-.020, .020),
                                anchor['noise_seed'], center=ANCHOR,
                                scenario=suite.removeprefix('local_'))
            yield dict(meta, sensor_seed=(SEED+1)*1000+i)
    elif suite in HISTORY:
        for meta in robust.cases(HISTORY[suite]):
            yield dict(meta, suite=suite, sensor_seed=meta['noise_seed'])
    else:
        raise ValueError(f'Unknown suite {suite}')


def get_case(suite, case):
    for meta in cases(suite):
        if meta['case'] == int(case):
            return meta
    raise KeyError((suite, case))


def _records(path, specs):
    """Check each published after-arm identity before rebasing it as the comparison arm."""
    names = {v:k for k,v in HISTORY.items()}
    strings = {'suite', 'split', 'scenario', 'mode', 'missed_steps'}
    with path.open(newline='') as stream:
        for raw in csv.DictReader(stream):
            if raw['mode'] != 'after' or raw['suite'] not in names:
                continue
            key = names[raw['suite']], int(raw['case'])
            row = {k:(v if k in strings or k.endswith('_flex_times_ms') else json.loads(v) if v else None)
                   for k,v in raw.items()}
            row.update(suite=key[0], mode='before', sensor_seed=row['noise_seed'])
            for k,v in specs[key].items():
                if row[k] != v:
                    raise ValueError(f'Historical mismatch in {path.name} {key} {k}')
            yield key, row


def archives():
    """Verify the original weights, approaches, geometry, scores and archive coverage."""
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
        rows = [saved[key][0] for key in saved if key[0] == suite]
        published = report[source]
        if (published['trials'] != len(rows) or
                any(published['after'][k] != sum(r[k] for r in rows) for k in robust.COUNTS) or
                published['after']['miss_ids'] != [r['case'] for r in rows if not r[HIT]]):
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


def grouped(pairs):
    result = {}
    for suite in SUITES:
        rows = [p for p in pairs if p['suite'] == suite]
        stats = result[suite] = robust.summarize(rows)
        stats['recovered_ids'] = [p['case'] for p in rows if p['after_'+HIT] and not p['before_'+HIT]]
        stats['lost_ids'] = [p['case'] for p in rows if p['before_'+HIT] and not p['after_'+HIT]]
        if suite in ('grid','jitter'):
            stats['centers'] = {str(c):robust.summarize([p for p in rows if p['center']==c])
                                for c in robust.PROBES}
        elif suite not in LOCAL:
            stats['bands'] = {b:robust.summarize([p for p in rows if p['split']==b]) for b,*_ in BANDS}
    return result


def audit(out, weights, jobs, rerun_baseline=False):
    out.mkdir(parents=True, exist_ok=True)
    hashes = dict(before_sha256=digest(BASELINE), after_sha256=digest(weights))
    archive, history = archives()
    # Keep original identities, but simulate both arms on a different numerical stack.
    replay = rerun_baseline or history['mujoco']!=mj.__version__ or history['numpy']!=np.__version__
    if replay:
        archive = {}
    checks = {} if replay else CHECKS
    history.update(reused=len(archive)-sum(map(len,checks.values())), rechecked=checks)
    suite = list(cases())
    tasks = ((weights, m, archive.get((m['suite'],m['case'])), m['case'] in checks.get(m['suite'],()))
             for m in suite)
    pairs, episodes, risers, progress = [], [], [], []
    route_rows, route_steps = [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for p, before, after in pool.map(run_pair, tasks):
            pairs.append(p)
            for row, steps, movement in (before, after):
                episodes.append(row)
                risers.extend(steps)
                progress.append(movement)
            if len(pairs)%16 == 0 or len(pairs)==len(suite):
                print(f"{len(pairs)}/{len(suite)} pairs, {p['suite']} #{p['case']}", flush=True)
        route_jobs = [(path, mode, meta) for meta in routes.routes()
                      for path,mode in ((BASELINE,'before'), (weights,'after'))]
        for row, steps in pool.map(routes.run_route, route_jobs):
            route_rows.append(row)
            route_steps.extend(steps)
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
                  local='Same #6082 geometry, speed ±0.008 m/s, start ±0.020 m, unique sensor seeds.',
                  means='Main means use only pairs with both arms active, parked and within 10%.',
                  active_only='Per-mode means on that mode’s active and parked runs, regardless of speed.',
                  common_active='Both arms active and parked, regardless of speed.',
                  stalled='Clean simulation with at least one riser not crossed by all four wheels.',
                  speed_window='First edge minus 0.25 m to last edge plus 0.25 m, using actual treads.',
                  routes=routes.route_summary(route_rows, MODES), **grouped(pairs))
    for label in SUITES:
        group = report[label]
        print(label, group['trials'], 'pairs', 'common', group['shared_hit'],
              *(f"{m} active {group[m]['active_pass']}, hit {group[m][HIT]}, "
                f"stalls {group[m]['stalled']}" for m in MODES), flush=True)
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
