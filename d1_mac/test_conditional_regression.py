"""Check the two native stair controllers and the packaged WASM driver.

From the repository root run
python -m d1_mac.test_conditional_regression .mac-cache/conditional-check --workers 2
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import unittest
from typing import Callable

from .conditional_actions import ROOT
from .drive_build import build
from .drive_server import Session
from .grip_split_value import BalancedValue, balanced_signatures
from .split_audit import SupportAudit
from .sprint_audit import evaluate as sprint
from .support_terrain import native as run_course
from .test_adaptive_regression import (
    base, terrain, impact_eval, nominal, collect_full_grip, full_grip_report,
    jump_report, jump_savings,
)

SWEEP = ('stairs_50', 'stairs_60', 'stairs_70', 'stairs_80', 'mixed_60', 'uneven')


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + '\n')


def native_policy(previous):
    if previous:
        return 'balanced-value', BalancedValue, balanced_signatures
    from .grip_conditional import Conditional, signatures
    return 'conditional', Conditional, signatures


@dataclass(frozen=True)
class Release:
    """Same driving and scoring protocol for successive pairs of stair policies."""
    results: Path
    previous: Path
    previous_sha256: str
    reference: str
    old_web: str
    new_web: str
    native: Callable
    keep_web_rows: bool = False

    @property
    def web_weights(self):
        return base.HERE / 'results' / f'grip_{self.new_web.lower()}_web' / 'policy.json'


CONDITIONAL = Release(
    ROOT, base.HERE / 'results/stair_effect/regression.json',
    '54444b6b122d79273366189a9f6ceedc55ebc4a546c76c94fbbca2feb1cc226f',
    '790832c', 'Effect', 'Conditional', native_policy,
)


def session_factory(policy, expected):
    def session(*args, **kwargs):
        s = Session(*args, stair_policy=policy, **kwargs)
        if type(s.grip) is not expected:
            raise ValueError(f'{s.name} did not load {policy}')
        return s
    return session


def fixed_trial(spec, policy, expected, observe=None):
    # Same evaluators as terrain.native(), distributed by route so the long
    # off-road courses can share cores with the much shorter stair trials.
    create = session_factory(policy, expected)

    def session(*args, **kwargs):
        instance = create(*args, **kwargs)
        if observe:
            observe(instance)
        return instance
    if spec is None:
        return sprint(session=session)
    if spec['name'].startswith('quad_'):
        return terrain.offroad(spec, session=session)
    return run_course(spec, True, use_range=True, session=session)


def swept_trial(spec, policy, expected, observe=None):
    """Keep the installed driver and add a read-only 500 Hz contact observer."""
    monitor = None

    def session(*args, **kwargs):
        nonlocal monitor
        s = session_factory(policy, expected)(*args, **kwargs)
        if observe:
            observe(s)
        profile = s.world.profile
        edges = [(x, z) for (x0, z0), (x, z) in zip(profile, profile[1:]) if x0 == x and z > z0]
        if len(edges) != 4:
            raise ValueError(s.name)
        monitor = SupportAudit(s.p, edges, 1 << 30)
        sensor_record = s.sensors.record

        def record(p, action):
            sensor_record(p, action)
            if p.d.qpos[0] > edges[0][0] - .70:
                monitor.record(p, action)
        s.sensors.record = record
        return s

    row = run_course(spec, True, use_range=True, session=session)
    crossed = [t for t in monitor.stairs if None not in t.cross_ms]
    return dict(route=spec['name'], speed=spec['speed'], state=row['terminal'],
                passed=row['terminal'] == 'finish' and len(crossed) == 4,
                active=sum(min(t.peak_command_air) >= 20 for t in crossed),
                upward_Ns=float(sum(map(sum, monitor.upward.values()))),
                trajectory_sha256=row['trajectory_sha256'])


def do_native(root, workers, previous, release=CONDITIONAL):
    policy, expected, weights = release.native(previous)
    before = weights()
    specs = list(terrain.scenarios())
    with ProcessPoolExecutor(workers) as pool:
        flat = pool.submit(fixed_trial, None, policy, expected)
        fixed = [pool.submit(fixed_trial, s, policy, expected) for s in specs]
        sweep = [pool.submit(swept_trial, dict(s, speed=v/100), policy, expected)
                 for s in specs if s['name'] in SWEEP for v in range(45, 81, 5)]
        records = dict(routes=[f.result() for f in fixed], sprint=flat.result())
        print(policy, 'fixed courses complete', flush=True)
        trials = [f.result() for f in sweep]
    if weights() != before or len(trials) != 48:
        raise ValueError(f'Incomplete sweep or changed weights during {policy} evaluation')
    fixed_path = root / ('previous.json' if previous else 'native.json')
    save(fixed_path, dict(records, policy=policy, weights=before))
    path = root / ('sweep-previous.json' if previous else 'sweep-native.json')
    save(path, dict(policy=policy, weights=before, rows=trials))


def sweep_pair(root, paired):
    old, new = (read(root / path) for path in ('sweep-previous.json', 'sweep-native.json'))
    # Repeated 0.60 m/s runs must exactly match the original suite without the observer.
    stats = {}
    for batch, key in ((old, 'previous'), (new, 'current')):
        rows = batch['rows']
        if batch['weights'] != paired[key]:
            raise ValueError('Sweep used different weights')
        by_route = {r['route']: r[key]['trajectory_sha256'] for r in paired['rows'] if r['route'] in SWEEP}
        if by_route != {r['route']: r['trajectory_sha256'] for r in rows if r['speed'] == .60}:
            raise ValueError('Contact observer altered trajectory')
        stats[key] = dict(passed=sum(r['passed'] for r in rows),
                          active4=sum(r['passed'] and r['active'] == 4 for r in rows))
    rows = []
    for a, b in zip(old['rows'], new['rows'], strict=True):
        if (a['route'], a['speed']) != (b['route'], b['speed']):
            raise ValueError('Different native sweep conditions')
        rows.append(dict(previous=a, current=b))
    return dict(stats, trials=len(rows), identical=sum(r['previous'] == r['current'] for r in rows), rows=rows)


def native_pair(root, specs, release):
    old, new = (read(root / path) for path in ('previous.json', 'native.json'))
    for data, previous in ((old, True), (new, False)):
        policy, _, signature = release.native(previous)
        if data['policy'] != policy or data['weights'] != signature():
            raise ValueError('Stale native logs for ' + policy)
    rows = []
    for a, b in zip(terrain.records(old, specs), terrain.records(new, specs), strict=True):
        if a[0] != b[0]:
            raise ValueError('Different native test conditions')
        (kind, name, speed, alt), _, _ = a
        rows.append(dict(test=kind, route=name, speed=speed, alternate=alt, identical=a == b,
                         previous=a[2], current=b[2]))
    if len(rows) != 45:
        raise ValueError('Expected 40 courses and 5 speed trials')
    return dict(previous=old['weights'], current=new['weights'], trials=len(rows),
                passed={k: sum(r[k]['passed'] for r in rows) for k in ('previous', 'current')},
                identical=sum(r['identical'] for r in rows),
                direction_changes_match=old['sprint']['direction_changes'] == new['sprint']['direction_changes'],
                speed_transitions_match=old['sprint']['transitions'] == new['sprint']['transitions'], rows=rows)


def crowds(root, engine, suite):
    base.collect_people(root, engine, *suite)
    print(engine, 'people', suite[0], flush=True)


def do_prior(root, workers, release):
    # Native nav_hub uses its own controller and never enables a stair head.
    do_native(root, workers, previous=True, release=release)
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(impact_eval.measure, (root / 'site', root / 'pairs', name, 'current'))
                for name in impact_eval.SUITES if name.startswith('native_')]
        jobs.extend(pool.submit(crowds, root, 'native', suite) for suite in base.SUITES)
        for job in jobs:
            job.result()


def do_web(root, workers, release):
    build(root / 'site')
    if read(root / 'site/controller.json').get('grip' + release.new_web) != read(release.web_weights):
        raise ValueError('Missing or stale WASM weights')
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(collect_full_grip, root, release.new_web),
                pool.submit(nominal.collect_navigator, root, policy=release.new_web),
                pool.submit(nominal.collect_navigator, root, policy=release.old_web, baseline=True),
                pool.submit(base.collect, root, 'wasm', list(terrain.scenarios())),
                pool.submit(impact_eval.measure, (root / 'site', root / 'pairs', 'wasm_eval', 'current'))]
        jobs.extend(pool.submit(crowds, root, 'wasm', suite) for suite in base.SUITES)
        for job in jobs:
            job.result()


def report(root, release):
    prior = read(release.previous)
    if (sha256(release.previous.read_bytes()).hexdigest() != release.previous_sha256 or prior['navigator']['changes']
            or any(prior['terrain'][e]['changes'] for e in base.ENGINES)):
        raise ValueError('Expected the unchanged previous regression suite')
    # All these releases agree on every fixed case. Apply the archived deltas
    # through Settle to compare each score and trajectory at recorded precision.
    specs = list(terrain.scenarios())
    nominal.summarize(root, specs, '6aef55b')
    results = read(root / 'regression.json')
    pairs = native_pair(root, specs, release)
    results.update(native_reference=release.reference, native_pair=pairs,
                   previous_fixed_suite=release.previous_sha256)
    results['native_sweep'] = sweep_pair(root, pairs)
    if results['crowd'] != prior['crowd']:
        raise ValueError('Pedestrian results changed')
    results['jump'] = jump_report(root)
    results['jump_savings'] = jump_savings(root)
    past = dict(prior['jump'])
    past.pop('matched_release', None)
    if past != results['jump'] or results['jump_savings'] != prior['jump_savings']:
        raise ValueError('Jump results changed')
    results['wasm_full_grip'] = full_grip_report(root, release.new_web)
    if read(root / 'site/controller.json').get('grip' + release.new_web) != read(release.web_weights):
        raise ValueError('Different WASM stair weights')
    results['web_policy_sha256'] = sha256(release.web_weights.read_bytes()).hexdigest()
    old_name, new_name = release.old_web.lower(), release.new_web.lower()
    old = read(root / 'navigator.json')
    new = read(root / f'navigator-{new_name}.json')
    changes = []
    for a, b in zip(old, new, strict=True):
        if (a['route'], a['v']) != (b['route'], b['v']):
            raise ValueError('Different Navigator test conditions')
        if a != b:
            changes.append(dict(previous=a, current=b))
    results['navigator_pair'] = {old_name: nominal.sweep_stats(old),
                                 new_name: nominal.sweep_stats(new), 'changes': changes}
    if release.keep_web_rows:
        results['navigator_pair']['rows'] = [
            {'previous': a, 'current': b} for a, b in zip(old, new, strict=True)
        ]
    dest = release.results / 'regression.json'
    save(dest, results)
    print('Saved', dest)
    check(results, release)


def check(data, release=CONDITIONAL):
    prior = read(release.previous)
    if not (data['previous_fixed_suite'] == release.previous_sha256
            == sha256(release.previous.read_bytes()).hexdigest()):
        raise ValueError('Changed fixed-suite reference')
    if data['web_policy_sha256'] != sha256(release.web_weights.read_bytes()).hexdigest():
        raise ValueError('Stale web results')
    if data['crowd'] != prior['crowd'] or data['jump_savings'] != prior['jump_savings']:
        raise ValueError('Unexpected crowd or energy measurements')
    if data['jump']['groups'] != prior['jump']['groups']:
        raise ValueError('Jump result differs from the matched release')
    sweep = data['native_sweep']
    if sweep['trials'] != 48 or len(sweep['rows']) != 48:
        raise ValueError('Incomplete native sweep')
    for key in ('previous', 'current'):
        rows = [r[key] for r in sweep['rows']]
        if {(r['route'], r['speed']) for r in rows} != {(k, v/100) for k in SWEEP for v in range(45, 81, 5)}:
            raise ValueError('Changed native sweep conditions')
        if sweep[key] != dict(passed=sum(r['passed'] for r in rows),
                              active4=sum(r['passed'] and r['active'] == 4 for r in rows)):
            raise ValueError('Incorrect native sweep summary')
    pair = data['native_pair']
    specs = [(r['name'], r['speed'], r.get('alternate')) for r in terrain.scenarios()]
    specs.extend(('flat', v, None) for v in (2.2, 2.3, 3., 4., 5.))
    if [(r['route'], r['speed'], r['alternate']) for r in pair['rows']] != specs:
        raise ValueError('Incorrect fixed driving conditions')
    for key, previous in (('previous', True), ('current', False)):
        if (pair[key] != release.native(previous)[2]() or pair['passed'][key] != 45
                or not all(r[key]['passed'] for r in pair['rows'])):
            raise ValueError(key + ' native regression')
    if (len(pair['rows']) != 45 or data['wasm_full_grip']['policy'] != release.new_web
            or not data['wasm_full_grip']['exact_match']):
        raise ValueError('Missing fixed trials')
    for engine in base.ENGINES:
        crowd = data['crowd'][engine]
        if crowd['arrived_stopped'] != 100 or crowd['collisions']:
            raise ValueError(engine + ' crowd regression')
        total = sum(r['passed'] for r in data['terrain'][engine]['scores'].values())
        if total != (45 if engine == 'native' else 109):
            raise ValueError(engine + ' fixed terrain regression')
    for arm in (release.old_web.lower(), release.new_web.lower()):
        if data['navigator_pair'][arm]['all']['passed'] != 48:
            raise ValueError('Navigator regression for ' + arm)
    for name, size in impact_eval.SUITES.items():
        group = data['jump']['groups'][name]
        if group['passed'] != size or group['settled'] != size:
            raise ValueError('Jump regression in ' + name)


class TestConditionalRegression(unittest.TestCase):
    def test_fixed_suite(self):
        check(read(ROOT / 'regression.json'))


def main(release, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('work', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--stage', choices=['prior', 'native', 'web', 'report', 'all'], default='all')
    args = parser.parse_args()
    root = args.work.resolve()
    (root / 'pairs').mkdir(parents=True, exist_ok=True)
    if args.stage in ('prior', 'all'):
        build(root / 'site')
        do_prior(root, args.workers, release)
    if args.stage in ('native', 'all'):
        do_native(root, args.workers, previous=False, release=release)
    if args.stage in ('web', 'all'):
        do_web(root, args.workers, release)
    if args.stage in ('report', 'all'):
        report(root, release)


if __name__ == '__main__':
    main(CONDITIONAL, __doc__)
