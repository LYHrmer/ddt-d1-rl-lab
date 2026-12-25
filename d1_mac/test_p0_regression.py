"""Replay the fixed terrain, speed and pedestrian suites outside the link planner.

From the repository root, with the Mac environment active:
    python -m d1_mac.test_p0_regression .mac-cache/p0reg
    cmp .mac-cache/p0reg/regression.json d1_mac/results/nav_p0/regression.json
    python -m d1_mac.test_p0_regression .mac-cache/p0reg --stress

Rebuild the WASM site and run both physics engines. All simulator logs are
written under the supplied working directory. Only the summary is tracked.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

from . import test_jump_terrain as terrain


HERE = Path(__file__).resolve().parent
ENGINES = ('native', 'wasm')
MAIN = '42,106,973,2026,7419'
EXTRA = ('17,58,721,1971,5625,19551,29131,73467,205446,867520,'
         '879,5611,28553,50880,75368,91552,116105,225832,361023,752882')
SUITES = (
    ('primary', MAIN, ['--case=all']),
    ('shifted', MAIN, ['--case=all', '--goal=4.6,0.5']),
    ('rear', MAIN, ['--case=rear']),
    ('rear-extra', EXTRA, ['--case=rear']),
    ('rear-passive', MAIN, ['--case=rear', '--no-react']),
)


def collect(root, engine, specs):
    site = root / 'site'
    result = terrain.native(specs) if engine == 'native' else terrain.web(site, specs)
    (root / f'{engine}.json').write_text(json.dumps(result, allow_nan=False))


def collect_people(root, engine, suite, seeds, args):
    cmd = ['node', HERE / 'test_nav_people.mjs', root/'site', '--mode=density',
           '--seeds=' + seeds, *args]
    if engine == 'native':
        cmd.append('--native')
    with (root / f'{engine}-{suite}.jsonl').open('w') as f:
        subprocess.run(cmd, stdout=f, check=True, env={**os.environ, 'PYTHON': sys.executable})


def table(name):
    path = HERE / 'results/nav_jump_rl' / name
    with path.open(newline='') as f:
        return list(csv.DictReader(f)), hashlib.sha256(path.read_bytes()).hexdigest()


def terrain_report(root, engine, specs, reference):
    run = json.loads((root / f'{engine}.json').read_text())
    cases = [r for r in reference if r['engine'] == engine]
    summary = {}
    for spec, trial in zip(specs, run['routes'], strict=True):
        if not trial['x'] >= spec['goal']:
            raise ValueError((engine, spec['name'], trial['x'], spec['goal']))
    for row, (spec, _, scores) in zip(cases, terrain.records(run, specs), strict=True):
        test, route, speed, alternate = spec
        observed = dict(test=test, route=route, command_mps=speed, alternate_mps=alternate)
        for name, value in scores.items():
            observed['new_' + name] = round(value, 8) if isinstance(value, float) else value
        # Compare every current-result field, including all 50 Hz route digests.
        for field, value in observed.items():
            if row[field] != ('' if value is None else str(value)):
                raise ValueError((engine, spec, field, row[field], value))
        if not scores['passed']:
            raise ValueError(f'{engine} failed {spec}')
        group = summary.setdefault(test, {'passed': 0})
        group['passed'] += 1
        if test == 'sprint' and speed == 5:
            for key in ('actual_mps', 'rmse_mps', 'brake_m', 'peak_pitch_deg'):
                group[key + '_at_5'] = round(scores[key], 8)
        if 'within_10pct' in scores:
            misses = group.setdefault('outside_10pct', [])
            if not scores['within_10pct']:
                misses.append(dict(route=route, command_mps=speed, actual_mps=scores['actual_mps']))
    if engine == 'wasm':
        # test_drive_terrain only reports an edge margin when both wheels of
        # that axle crossed. The stricter active-lift check is separate.
        for case in run['terrain']:
            if len(case['perAxle']) != 4 or any(
                len(edge) != 2 or any(axle['edgeMM'] is None for axle in edge)
                for edge in case['perAxle']
            ):
                raise ValueError(('Missing wheel passage', case['route'], case['v']))
        summary['terrain']['four_active_edges'] = sum(r['active'] == 4 for r in run['terrain'])
    return summary


def crowd_report(root, engine, reference):
    rows = []
    for suite, _, _ in SUITES:
        path = root / f'{engine}-{suite}.jsonl'
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r['mode'] != 'density' or r['engine'] != engine or r['dt'] != 60:
                raise ValueError(f'Unexpected settings in {path}')
            rows.append(dict(r, suite=suite, goalX=r['goal']['x'], goalY=r['goal']['y']))
    cases = [r for r in reference if r['engine'] == engine]
    for case, r in zip(cases, rows, strict=True):
        for field, expected in case.items():
            if field != 'sameAsPrior' and str(r[field]) != expected:
                raise ValueError((engine, r['suite'], r['seed'], field, expected, r[field]))
        if not (r['stopped'] and r['success'] and r['state'] == 'arrived' and r['envelopeOK']):
            raise ValueError((engine, r['suite'], r['seed'], r['state']))
    near = min(rows, key=lambda r: r['minGap'])
    return dict(episodes=len(rows), arrived_stopped=sum(r['success'] for r in rows),
                collisions=sum(r['state'] == 'collision' for r in rows),
                min_pedestrian_gap_m=near['minGap'], min_static_gap_m=min(r['staticGap'] for r in rows),
                closest={k: near[k] for k in ('suite', 'kind', 'seed', 'closestAt')},
                mean_seconds=round(statistics.mean(r['seconds'] for r in rows), 4))


def summarize(root, specs):
    trials, terrain_hash = table('terrain.csv')
    people, crowd_hash = table('crowd.csv')
    if (len(trials), len(people)) != (154, 200):
        raise ValueError('Expected the complete fixed regression suite')
    result = {
        'scope': 'Nominal physics, fixed courses and seeds, no link routing or domain shifts.',
        'reference': '7ae731c:d1_mac/results/nav_jump_rl/',
        'reference_sha256': {'terrain.csv': terrain_hash, 'crowd.csv': crowd_hash},
        'comparison': 'Exact at archived precision for all current metrics and 50 Hz route digests.',
        'gap': 'Robot centre to pedestrian surface at 60 ms intervals, planning radius 0.62 m.',
        'terrain': {e: terrain_report(root, e, specs, trials) for e in ENGINES},
        'crowd': {e: crowd_report(root, e, people) for e in ENGINES},
    }
    path = root / 'regression.json'
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('Matched 154 terrain/speed and 200 pedestrian cases:', path)


def stress_trial(spec, domain):
    """Independently check the end position and the four wheel centres in MuJoCo."""
    import numpy as np
    from .drive_server import Session, DT
    from .p0_meter import apply_domain
    name = spec['name']
    sprint = name == 'flat'
    session = Session(name, support=True, use_range=True)
    p = session.p
    apply_domain(p, domain)
    delay = domain.get('delay', 0)
    if not sprint:
        profile = session.world.profile
        edges = [(x, z) for (x0, z0), (x, z) in zip(profile, profile[1:]) if x0 == x and z > z0]
        if len(edges) != 4:
            raise ValueError(name)
        # Count only crossings in the forward direction. This is a geometric
        # passage check, not a claim of active lift or a clearance measurement.
        previous = p.d.geom_xpos[p.w, 0].copy()
        edge_x = np.array([x for x, _ in edges])[:, None]
        seen = np.zeros((4, 4), dtype=bool)
    history = []
    state = 'timeout'
    for tick in range(spec['ticks']):
        if tick >= delay:
            target = 0. if sprint and tick - delay >= 500 else spec['speed']
            session.command({'speed': target}, tick * DT)
        session.step(tick * DT)
        x, y = p.d.qpos[:2]
        history.append((x, y, *p.d.qvel[:2], math.degrees(p.pitch())))
        if not sprint:
            wheels = p.d.geom_xpos[p.w]
            now = wheels[:, 0]
            seen |= (previous < edge_x) & (edge_x <= now)
            previous = now.copy()
        if session.terminal and session.terminal != 'finish':
            state = session.terminal
        elif x < -2.4 or abs(y) > session.width / 2 - .32:
            state = 'boundary'
        elif not sprint and x >= spec['goal']:
            state = 'finish'
        elif session.terminal:
            state = 'early_finish'
        elif not sprint and tick >= 125 and x - history[-126][0] < .04:
            state = 'stall'
        else:
            continue
        break
    x, y, vx, vy, pitch = np.array(history).T
    row = dict(route=name, state=state, passed=False, seconds=len(x) * DT,
               end_x_m=float(x[-1]), max_y_m=float(abs(y).max()), peak_pitch_deg=float(abs(pitch).max()))
    if sprint and len(x) == 650 and state == 'timeout':
        cruise = vx[250:500]
        stopped = bool(np.max(np.hypot(vx[-25:], vy[-25:])) <= .05)
        rmse = float(np.sqrt(np.mean((cruise - 5.)**2)))
        row.update(state='stopped' if stopped else 'moving', actual_mps=float(cruise.mean()),
                   rmse_mps=rmse, brake_m=float(x[499:].max() - x[499]),
                   passed=stopped and rmse < .03 and row['max_y_m'] < .10 and row['peak_pitch_deg'] < 5.)
    elif not sprint:
        back = float((wheels[:, 0] - p.m.geom_size[p.w, 0]).min() - edges[-1][0])
        elevation = float(wheels[:, 2].min() - edges[-1][1])
        row.update(wheel_edge_crossings=int(seen.sum()), target_x_m=spec['goal'],
                   rear_margin_m=back, wheel_center_above_top_m=elevation,
                   passed=bool(state == 'finish' and seen.all() and back >= 0. and elevation > 0.))
    return {k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()}


def stress(root):
    # These four points are separate from both training and route evaluation.
    domains = [{},
               dict(mass=.95, inertia=.98, damping=1.09, mu=1.08, delay=1),
               dict(mass=1.06, inertia=1.09, damping=.90, mu=.83, delay=1),
               dict(mass=.86, inertia=.84, damping=.82, mu=.51, delay=2),
               dict(mass=1.16, inertia=1.19, damping=1.18, mu=.38, delay=4)]
    specs = [dict(name='flat', ticks=650, speed=5.)]
    specs += [s for s in terrain.scenarios() if s['name'].startswith('stairs_') or s['name'] == 'mixed_60']
    report = dict(
        scope='Native fixed control, no link planner. Nominal anchor plus four separate stress points.',
        delay='Command delay in 20 ms ticks. Evaluator clock starts before the delay.',
        flat='5 m/s for 10 s, 3 s brake. Same speed, braking and posture limits as sprint regression.',
        terrain='0.60 m/s command. Require 16 forward wheel-edge crossings and all wheels past the last step at the goal.',
        points=[])
    for d in domains:
        rows = [stress_trial(s, d) for s in specs]
        report['points'].append(dict(domain=d, rows=rows))
        print(d, {r['route']: r['state'] for r in rows}, flush=True)
    (root / 'regression_stress.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    if not all(r['passed'] for r in report['points'][0]['rows']):
        raise ValueError('Nominal anchor failed')


def main():
    from .drive_build import build
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workdir', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--stress', action='store_true', help='Run only the extra native stress suite')
    args = parser.parse_args()
    root = args.workdir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.stress:
        return stress(root)
    build(root / 'site')
    specs = list(terrain.scenarios())
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(collect, root, engine, specs) for engine in ENGINES]
        jobs.extend(pool.submit(collect_people,root,engine,*suite)
                    for suite in SUITES for engine in ENGINES)
        for job in jobs:
            job.result()
    summarize(root, specs)


if __name__ == '__main__':
    main()
