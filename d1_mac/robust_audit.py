"""Frozen paired tests on straight D1 staircases, with matched camera and geometry seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from . import elevation_audit as previous
from . import advance_audit as advance, smooth_audit as smooth, balance_audit as balance
from .clear_audit import distribution
from .d435_run import digest
from .drive_audit import speed_metrics
from .drive_stall import approaches, PROBES
from .mixed_eval import write_csv
from .robust_env import run_episode, geometry, BASELINE

SEED = 261606
ARCHIVE = Path(__file__).parent/'results/elevation/audit'
SCENARIOS = ('clean', 'sensor', 'terrain', 'combined')
SUITES = ('previous', 'grid', 'jitter', *SCENARIOS)
MODES = ('before', 'after')
BANDS = previous.BANDS


def _case(suite, i, band, speed, seed, start, noise_seed=0, center=None, grid_index=None,
          *, scenario=None):
    if scenario is None:
        scenario = suite if suite in SCENARIOS else 'clean'
    rises, treads = geometry(scenario, noise_seed)
    if len(rises) != 4 or len(treads) != 3:
        raise ValueError('Expected four risers and three inter-edge distances')
    shape = {f'rise{j}_mm':1000.*float(h) for j, h in enumerate(rises, 1)}
    shape.update({f'tread{j}_mm':1000.*float(d) for j, d in enumerate(treads, 1)})
    return dict(suite=suite, case=i, split=band, scenario=scenario, noise_seed=noise_seed,
                speed=float(speed), seed=seed, start=float(start), distance_m=2.-float(start),
                offset=0., center=center, grid_index=grid_index, **shape,
                window_m=.50+sum(float(t) for t in treads))


def _independent(seed_base=SEED, first_id=6070):
    """Identical command, distance, P1 and environmental seed across scenarios."""
    rng = np.random.default_rng(seed_base)
    i, n = first_id, 8
    for band, lo, hi in BANDS:
        near, far = (1.86, 1.92) if band == 'focus' else (1.65, 2.35)
        for seed in (41, 42, 43):
            speeds = lo+(hi-lo)*(np.arange(n)+rng.random(n))/n
            distances = near+(far-near)*(rng.permutation(n)+rng.random(n))/n
            for v, distance in zip(speeds, distances):
                yield i, band, v, seed, 2.-distance, seed_base*1000+i-first_id
                i += 1


def cases(suite=None):
    """Each pair has a unique (suite, case). Grid centers retain their published ID."""
    if suite is None:
        for group in SUITES:
            yield from cases(group)
    elif suite == 'previous':
        for i, (band, v, _, seed, start) in previous.cases():
            yield _case(suite, i, band, v, seed, start)
    elif suite == 'grid':
        grid = [(c, spec) for c, spec in approaches() if c in PROBES]
        for j, (center, (band, seed, v, start)) in enumerate(grid):
            i = center if j < len(PROBES) else 6166+j-len(PROBES)
            yield _case(suite, i, band, v, seed, start, center=center, grid_index=j)
    elif suite == 'jitter':
        rng = np.random.default_rng(SEED+1)
        for j, (center, (_, seed, v, start)) in enumerate(list(approaches())[:len(PROBES)]):
            for k in range(25):
                yield _case(suite, 6214+j*25+k, 'mid', v+rng.uniform(-.001, .001), seed,
                            start+rng.uniform(-.003, .003), center=center)
    elif suite in SCENARIOS:
        for spec in _independent():
            yield _case(suite, *spec)
    else:
        raise ValueError(f'Unknown suite {suite}')


def get_case(suite, case):
    for meta in cases(suite):
        if meta['case'] == int(case):
            return meta
    raise KeyError((suite, case))


def validate_geometry(meta, steps):
    if len(steps) != 4:
        raise ValueError('Missing step records')
    x = 2.
    for i, step in enumerate(steps, 1):
        if (step['step'] != i or abs(step['edge_m']-x) > 1.e-9
                or abs(step['rise_mm']-meta[f'rise{i}_mm']) > 1.e-7):
            raise ValueError(f"Incorrect geometry at {meta['suite']} #{meta['case']} riser {i}")
        if i < 4:
            x += meta[f'tread{i}_mm']/1000.


def measure(task):
    weights, mode, meta = task
    row, steps, _ = run_episode(weights, meta['seed'], meta['speed'], meta['start'],
                                audit_type=previous.StairAudit, scenario=meta['scenario'],
                                noise_seed=meta['noise_seed'], sensor_seed=meta.get('sensor_seed'))
    return records(mode,meta,row,steps)


def records(mode,meta,row,steps):
    """Shared score extraction for reference and batched rollouts."""
    validate_geometry(meta, steps)
    if row['traverse_s'] is not None and not math.isclose(
            row['traverse_s']*row['traverse_mps'], meta['window_m'], abs_tol=1.e-10):
        raise ValueError('Speed denominator disagrees with the actual edge spacing')
    row.pop('xs')
    movement = advance.progress(row.pop('positions'), steps[1])
    row.update(meta, mode=mode)
    smooth.annotate(row, steps)
    row.update(balance.support(row))
    row.update(speed_metrics(row))
    missing = next((r['step'] for r in steps if not r['crossed']), None)
    row.update(uncrossed_step=missing, stalled=int(row['clean'] and missing is not None),
               rear2_accumulated_ns=steps[1]['rear_upward_impulse_ns'],
               rear2_contact_ms=steps[1]['rear_precontact_ms'])
    row.update({k:movement[k] for k in advance.DISTANCES})
    return row, [dict(**meta, mode=mode, **s) for s in steps], dict(**meta, mode=mode, **movement)


COUNTS = ('clean', 'term', 'nonwheel', 'complete', 'park_pass', 'active_pass',
          'active_traverse_within_10pct', 'active_traverse_within_5pct',
          'within', 'within_5pct', 'stalled', 'rear23_free', 'rear23_positive_edge')
METRICS = ('traverse_mps', 'bias_pct', 'abs_bias_pct', 'speed_std_mps', 'speed_span_mps',
           'traverse_min_mps', 'traverse_max_mps', 'over_pct', 'under_pct', 'near_stop_ms',
           'max_pitch_deg', 'max_roll_deg', 'front_upward_impulse_ns', 'rear_upward_impulse_ns',
           'upward_impulse_ns', 'total_impulse_ns', 'rear23_upward_impulse_ns',
           'rear23_min_edge_mm', 'rear2_edge_mm', 'rear3_edge_mm', 'rear2_contact_ms',
           'rear2_dx180_mm', 'rear2_wheel_dx180_mm', 'front3_jx_ns',
           *(f'{a}{i}_upward_impulse_ns' for a in ('front','rear') for i in range(1,5)))


def pair(meta, first, second):
    if first['mode'] != 'before' or second['mode'] != 'after':
        raise ValueError('Unexpected policy comparison order')
    p = previous.paired(meta, first, second)
    for mode, row in zip(MODES, (first, second)):
        for k in (*COUNTS, 'uncrossed_step', 'camera_frames', 'dropped_frames', 'steps_passed',
                  'steps_active', 'x_end'):
            p[mode+'_'+k] = row[k]
    return p


def averages(rows, mode):
    summary = {}
    for k in METRICS:
        values = [p[mode+'_'+k] for p in rows if p[mode+'_'+k] is not None]
        summary[k] = dict(valid=len(values), mean=float(np.mean(values)) if values else None)
    return summary


def summarize(rows):
    """Count all outcomes. For each comparison keep the same successful pairs in both means."""
    active = [p for p in rows if p['both_active']]
    hit = [p for p in rows if p['both_active_within']]
    stats = dict(trials=len(rows), shared_active=len(active), shared_hit=len(hit),
                 shared_5pct=sum(p['both_active_within_5pct'] for p in rows),
                 active_only={}, common_active={})
    for mode in MODES:
        group = stats[mode] = {k:sum(p[mode+'_'+k] for p in rows) for k in COUNTS}
        group['camera_frames'] = sum(p[mode+'_camera_frames'] for p in rows)
        group['dropped_frames'] = sum(p[mode+'_dropped_frames'] for p in rows)
        group['stall_ids'] = [p['case'] for p in rows if p[mode+'_stalled']]
        group['stall_by_step'] = {str(n):sum(p[mode+'_stalled'] and p[mode+'_uncrossed_step']==n
                                             for p in rows) for n in range(1,5)}
        group['miss_ids'] = [p['case'] for p in rows if not p[mode+'_active_traverse_within_10pct']]
        eligible = [p for p in rows if p[mode+'_active_pass']]
        stats['active_only'][mode] = averages(eligible, mode)
        stats['common_active'][mode] = averages(active, mode)
    for mode in (*MODES, 'delta'):
        stats.setdefault(mode, {}).update({k:distribution([p[mode+'_'+k] for p in hit])
                                            for k in METRICS})
    for k in ('active_pass', 'park_pass', 'active_traverse_within_10pct', 'active_traverse_within_5pct'):
        changes = [p['after_'+k]-p['before_'+k] for p in rows]
        stats[k] = dict(gained=changes.count(1), lost=changes.count(-1))
    return stats


def archives():
    """Check before-policy rollouts against the two published clean experiments."""
    report = json.loads((ARCHIVE/'summary.json').read_text())
    if report['after_sha256'] != digest(BASELINE):
        raise ValueError('Unexpected frozen clean policy')
    records = {r['case']:r for r in smooth._records(ARCHIVE/'episodes.csv') if r['source']!='history'}
    steps = {(r['case'], r['step']):r for r in smooth._records(ARCHIVE/'risers.csv') if r['source']!='history'}
    with (ARCHIVE/'local.csv').open(newline='') as f:
        local = {int(r['index']):r for r in csv.DictReader(f) if r['mode']=='after'}
    if (len(records), len(steps), len(local)) != (96,384,50):
        raise ValueError('Incomplete prior experiments')
    return records, steps, local


def check_archive(reference, row, steps):
    episodes, risers, local = reference
    i = row['case']
    if row['suite'] == 'previous':
        for actual, expected in [(row, episodes[i]), *((r, risers[i,r['step']]) for r in steps)]:
            for k, v in expected.items():
                if k not in ('mode', 'source') and actual[k] != v:
                    raise ValueError(f'Previous-suite mismatch #{i} {k}')
    elif row['suite'] == 'grid':
        r = local[row['grid_index']]
        keys = dict(speed='speed', seed='seed', center='center', x='start', active='active_pass',
                    park='park_pass', hit='active_traverse_within_10pct', actual='traverse_mps',
                    bias='bias_pct', pitch='max_pitch_deg', std='speed_std_mps', span='speed_span_mps',
                    rmse='traverse_rmse_mps', rear='rear_upward_impulse_ns', up='upward_impulse_ns',
                    dx2='rear2_dx180_mm', front3_jx_ns='front3_jx_ns',
                    rear2_accumulated_ns='rear2_accumulated_ns', rear2_precontact_ms='rear2_contact_ms')
        for k, field in keys.items():
            if (float(r[k]) if r[k] else None) != row[field]:
                raise ValueError(f'Local regression mismatch #{i} {k}')


def run_pair(job):
    meta, weights = job
    before = measure((BASELINE, 'before', meta))
    after = measure((weights, 'after', meta))
    return pair(meta, before[0], after[0]), before, after


def grouped(pairs):
    result = {}
    for suite in SUITES:
        rows = [p for p in pairs if p['suite'] == suite]
        stats = result[suite] = summarize(rows)
        if suite in ('grid', 'jitter'):
            stats['centers'] = {str(c):summarize([p for p in rows if p['center']==c]) for c in PROBES}
        else:
            stats['bands'] = {b:summarize([p for p in rows if p['split']==b]) for b, *_ in BANDS}
    return result


def audit(out, weights, jobs):
    out.mkdir(parents=True, exist_ok=True)
    hashes = dict(before_sha256=digest(BASELINE), after_sha256=digest(weights))
    reference = archives()
    suite = list(cases())
    pairs, episodes, risers, progress = [], [], [], []
    route_rows, route_steps = [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for p, before, after in pool.map(run_pair, ((meta, weights) for meta in suite)):
            check_archive(reference, before[0], before[1])
            pairs.append(p)
            for row, steps, movement in (before, after):
                episodes.append(row)
                risers.extend(steps)
                progress.append(movement)
            if len(pairs)%16 == 0 or len(pairs) == len(suite):
                print(f"{len(pairs)}/{len(suite)} pairs, {p['suite']} #{p['case']}", flush=True)
        tasks = [(path, mode, meta) for meta in previous.routes()
                 for path, mode in ((BASELINE,'before'), (weights,'after'))]
        for row, steps in pool.map(previous.run_route, tasks):
            route_rows.append(row)
            route_steps.extend(steps)
    if digest(BASELINE)!=hashes['before_sha256'] or digest(weights)!=hashes['after_sha256']:
        raise RuntimeError('Policy changed during evaluation')
    write_csv(out/'pairs.csv', pairs)
    write_csv(out/'episodes.csv', episodes)
    write_csv(out/'risers.csv', risers)
    write_csv(out/'progress.csv', progress)
    write_csv(out/'routes.csv', route_rows)
    write_csv(out/'route_risers.csv', route_steps)
    with (out/'failures.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(r for r in episodes if not r['active_traverse_within_10pct'])
    report = dict(**hashes, holdout_seed=SEED, jitter_seed=SEED+1, trials=len(suite),
                  mujoco=mj.__version__, numpy=np.__version__, scenarios=SCENARIOS,
                  bands=BANDS, archived_rechecks=dict(previous=len(reference[0]), grid=len(reference[2])),
                  means='Main means use only pairs with both arms active, parked and within 10%.',
                  active_only='Per-mode means on that mode’s active and parked runs, regardless of speed.',
                  common_active='Both arms active and parked, regardless of speed.',
                  stalled='Clean simulation with at least one riser not crossed by all four wheels.',
                  speed_window='First edge minus 0.25 m to last edge plus 0.25 m, using actual treads.',
                  routes=previous.route_summary(route_rows, MODES), **grouped(pairs))
    for label in SUITES:
        group = report[label]
        print(label, group['trials'], 'pairs', 'common', group['shared_hit'],
              *(f"{mode} active {group[mode]['active_pass']}, hit {group[mode]['active_traverse_within_10pct']}, "
                f"stalls {group[mode]['stalled']}" for mode in MODES), flush=True)
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    audit(args.out, args.weights, args.jobs)
