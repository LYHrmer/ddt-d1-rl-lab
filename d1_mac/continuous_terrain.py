"""Independent paired routes for rough panels, slopes and high stairs.

    python -m d1_mac.continuous_terrain OUT --weights PATH --jobs 8

Use a fresh TimingDriver per arm and identical geometry, starts and speed
commands. Scoring sees geometry and solver contacts. The actor sees neither.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from .d435_run import digest
from .elevation_audit import StairAudit
from .mixed import course, episode, START, DT
from .mixed_eval import write_csv
from .split_audit import SupportAudit
from .timing import TimingDriver
from .timing_eval import Recorder

BASELINE = Path(__file__).parent/'results/hard/fit/final.npz'
SEED = 262431
BANDS = (('low',.45,.55), ('mid',.55,.75), ('fast',.75,.80))
MODES = ('before', 'after')
# Geometry in millimetres. Positive grade climbs first, negative descends first.
ROUTES = {
    'flat': ('flat', 0, (), ()),
    'rough': ('plain', 0, (), ()),
    **{f'plain_{grade:+d}': ('plain', grade, (), ()) for grade in (4,-4,7,-7)},
    **{f'stairs_{h}': ('stairs', 0, (h,)*4, (300,)*3) for h in (55,60,70,80,100)},
    'uneven': ('stairs', 0, (50,60,70,60), (285,315,295)),
    'mixed_40': ('mixed', 4, (40,), ()),
    **{f'mixed_{h}': ('mixed', 4, (h,)*4, (300,)*3) for h in (50,60)}
}
COUNTS = ('clean', 'wheels_crossed', 'reached', 'stopped', 'park_pass', 'active_pass', 'false_lift',
          'within', 'active_traverse_within_10pct', 'hit')


def cases():
    """Pair a six-bin start design with two speed strata in each band."""
    rng = np.random.default_rng(SEED)
    starts = .7*((rng.permutation(6)+rng.random(6))/6.-.5)
    approaches = []
    for band, lo, hi in BANDS:
        for v in lo+(hi-lo)*(np.arange(2)+rng.random(2))/2.:
            i = len(approaches)
            approaches.append(dict(split=band, speed=float(v), start=float(starts[i]),
                                   seed=41+i%3, layout=SEED*1000+i))
    for k, (route, (kind, grade, heights, gaps)) in enumerate(ROUTES.items()):
        drive = 9.4 if kind=='mixed' and len(heights)==4 else (8.5 if kind in ('plain','mixed') else 5.)
        first = 6.3 if kind=='mixed' else 2.
        window = (first-.25, first+sum(gaps)/1000.+.25) if heights else (.7, 5. if kind=='plain' else 3.7)
        for i, a in enumerate(approaches):
            yield dict(case=6*k+i+1, route=route, kind=kind, grade_deg=grade, risers=len(heights),
                       approach=i+1, **a, drive_m=drive, brake_tick=START+round(drive/a['speed']/DT),
                       window_start_m=window[0], window_end_m=window[1])


class Finish:
    def metrics(self, p, term):
        return dict(super().metrics(p, term), last_wheel_x_m=float(min(p.d.geom_xpos[p.w,0])))


class StairFinish(Finish, StairAudit):
    """Use the same four-riser observer as the historical control."""


class RouteFinish(Finish, SupportAudit):
    """MixedAudit with the interpolated speed window and contact impulses."""
    def __init__(self, p, edges, brake_tick, *, window):
        super().__init__(p, edges, brake_tick)
        if not edges:
            # PaceAudit needs four ordered marks, the middle pair defines
            # stair-only speed, which has no meaning on flat ground.
            self.marks = (window[0], window[0], window[1], window[1])


def score(meta, row, steps):
    n = len(steps)
    if n != meta['risers']:
        raise ValueError('Incorrect route geometry')
    travel = row['x_end']-meta['start']
    reached = (row['last_wheel_x_m'] > steps[-1]['edge_m']+.30 if n else
               travel >= .90*meta['drive_m'])
    stopped = (row['stop_peak'] is not None and row['stop_peak']<=.05 and
               row['rollback_mm'] is not None and row['rollback_mm']<=10.)
    park = int(reached and stopped and row['park_pass'])
    actual = row['traverse_mps']
    if actual is not None and not np.isclose(actual*row['traverse_s'],
            meta['window_end_m']-meta['window_start_m'], rtol=0., atol=1.e-9):
        raise ValueError('Travel interval does not match route')
    ratio = actual/meta['speed'] if actual is not None else None
    within = int(ratio is not None and .90<=ratio<=1.10)
    active = int(park and row['active_pass']) if n else None
    false_lift = None if n else int(bool(row['front_flex_count'] or row['rear_flex_count']))
    hit = within*(active if n else park)
    missed = next((s['step'] for s in steps if not s['crossed']), None)
    failures = (('unclean', not row['clean']), ('incomplete_crossing', missed is not None),
                ('short_of_goal', not reached), ('unstable_stop', not stopped),
                ('insufficient_support', not park), ('inactive_lift', n and not active),
                ('incomplete_window', ratio is None), ('speed', not within))
    fields = ('mode','clean','term','nonwheel','x_end','last_wheel_x_m','rollback_mm','stop_peak',
              'sustained_ms','max_pitch_deg','max_roll_deg','most_edges',
              'steps_passed','steps_active','front_flex_count','rear_flex_count','traverse_s',
              'traverse_mps','traverse_rmse_mps','traverse_min_mps','traverse_max_mps')
    result = {key:row[key] for key in fields}
    result.update(meta, traveled_m=travel, reached=int(reached), stopped=int(stopped),
                  park_pass=park, active_pass=active, false_lift=false_lift, traverse_ratio=ratio,
                  within=within, active_traverse_within_10pct=hit if n else None, hit=hit,
                  wheels_crossed=int(missed is None) if n else None, uncrossed_step=missed,
                  failure=next((name for name, flag in failures if flag), None))
    return result


def run_pair(task):
    weights, meta = task
    kind, grade, heights, gaps = ROUTES[meta['route']]
    geometry = None
    if len(heights)==4:
        geometry = (tuple(h/1000. for h in heights), tuple(g/1000. for g in gaps))
    world = course(kind, seed=meta['layout'], grade=grade, d435=True, stair_geometry=geometry)
    if heights:
        first = 6.3 if kind=='mixed' else 2.
        expected = [(first+sum(gaps[:i])/1000., sum(heights[:i+1])/1000.) for i in range(len(heights))]
        np.testing.assert_allclose(world.edges, expected, rtol=0., atol=1.e-12)
    audit = StairFinish if geometry else partial(RouteFinish, window=(meta['window_start_m'],meta['window_end_m']))
    episodes, risers = [], []
    for mode, path in zip(MODES, (BASELINE, weights)):
        driver = Recorder(TimingDriver(meta['seed'], path, d435=True), mode)
        row, steps, _ = episode(world, driver, meta['speed'], meta['brake_tick'], meta['start'], audit_type=audit)
        driver.annotate(row, steps)
        episodes.append(score(meta, row, steps))
        risers.extend(dict(**meta, mode=mode, **s) for s in steps)
    return episodes, risers


def summarize(rows):
    summary = dict(trials=len(rows))
    for key in COUNTS:
        values = [r[key] for r in rows]
        summary[key] = None if None in values else sum(values)
    for key in ('traveled_m','traverse_mps','traverse_ratio'):
        values = [r[key] for r in rows if r[key] is not None]
        summary[key+'_n'] = len(values)
        summary[key+'_mean'] = float(np.mean(values)) if values else None
    summary['missed'] = [r['case'] for r in rows if not r['hit']]
    return summary


def evaluate(out, weights, jobs=8):
    if jobs < 1:
        raise ValueError('Expected positive worker count')
    start = perf_counter()
    paths = dict(before=BASELINE, after=weights)
    hashes = {m+'_sha256':digest(p) for m,p in paths.items()}
    specs = list(cases())
    # Run the longest routes first and restore case order before publishing.
    tasks = sorted(specs, key=lambda m:-m['brake_tick'])
    results = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for meta, result in zip(tasks,pool.map(run_pair, ((weights,m) for m in tasks)),strict=True):
            results[meta['case']] = result
            if len(results)%12==0 or len(results)==len(specs):
                print(f'{len(results)}/{len(specs)} pairs', flush=True)
    if any(digest(p)!=hashes[m+'_sha256'] for m,p in paths.items()):
        raise ValueError('Policy changed during terrain evaluation')
    pairs, episodes, risers = [], [], []
    for m in specs:
        rows, steps = results[m['case']]
        pair = m.copy()
        for mode, row in zip(MODES,rows,strict=True):
            if row['mode']!=mode or any(row[k]!=v for k,v in m.items()):
                raise ValueError('Mismatched paired approach')
            pair.update({mode+'_'+k:row[k] for k in (*COUNTS,'traveled_m','traverse_mps','uncrossed_step','failure')})
        pairs.append(pair)
        episodes.extend(rows)
        risers.extend(steps)
    routes = {}
    for name,(kind,grade,heights,gaps) in ROUTES.items():
        stats = routes[name] = dict(kind=kind,grade_deg=grade,rises_mm=list(heights),treads_mm=list(gaps))
        for mode in MODES:
            group = [r for r in episodes if r['route']==name and r['mode']==mode]
            if len(group)!=6:
                raise ValueError('Expected six paired approaches per route')
            stats[mode] = summarize(group)
        print(name, 'hits', stats['before']['hit'], '->', stats['after']['hit'], flush=True)
    report = dict(**hashes, seed=SEED, jobs=jobs, trials=len(pairs), episodes=len(episodes),
                  numpy=np.__version__, mujoco=mj.__version__, routes=routes,
                  definition=dict(
                      design='Same six randomized starts, speeds, P1 actors and panel seeds across routes. No injected sensor faults.',
                      plain='Uneven panels at x=0.95..1.95 m with nine heights in 2..18 mm. First grade at 2.35..3.35 m, opposite at 3.75..4.75 m. Mixed continues to stairs at x=6.30 m.',
                      wheels_crossed='All four wheels crossed all risers at least once, including runs that later rolled back. Not applicable without stairs.',
                      reached='Final rearmost wheel centre >30 cm beyond last edge. Without stairs require net travel >=90% of commanded route distance.',
                      stopped='Final 0.5 s peak horizontal speed <=0.05 m/s and <=10 mm rollback after braking.',
                      park_pass='Reached, stopped and clean. Stairs also require all wheels past each edge and >=100 ms support on the final tread.',
                      active_pass='Park pass with active lift by all four wheels at each riser. Not applicable without stairs.',
                      false_lift='At least one commanded knee retraction over 0.05 rad on a route without stairs.',
                      within='Mean speed between first forward crossings of window_start_m and window_end_m within 10% of command. Missing interval fails. Means omit only missing intervals.',
                      hit='Within and active_pass for stairs, within and park_pass for routes without stairs. False lift reported separately.'),
                  elapsed_s=perf_counter()-start)
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('pairs',pairs),('episodes',episodes),('risers',risers)]:
        write_csv(out/(name+'.csv'),rows)
    with (out/'failures.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(episodes[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(r for r in episodes if not r['hit'])
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    evaluate(args.out, args.weights, args.jobs)
