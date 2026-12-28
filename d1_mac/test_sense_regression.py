"""Run paired Delta and Sense trials through the native and WASM drivers."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import mean
import subprocess
import sys
import unittest

from . import impact_eval
from .grip_delta import Delta, signatures as delta_signatures
from .test_adaptive_regression import PAIRS, POWER_PAIRS, base, nominal, terrain
from .test_conditional_regression import (
    Release, SWEEP, build, do_prior, fixed_trial, native_pair, read, save,
    sweep_pair, swept_trial,
)
from .test_delta_regression import DELTA


def native_policy(previous):
    if previous:
        return 'delta', Delta, delta_signatures
    from .grip_sense import Sense, signatures
    return 'sense', Sense, signatures


SENSE = Release(DELTA.results.parent / 'stair_sense', DELTA.results / 'regression.json',
                '886f703dc5bc559ed36a3f7f3bb3c18b9f4c29c1bc0c85d371d28776f0d92124',
                '068bdd1', 'Delta', 'Sense', native_policy, keep_web_rows=True)

ENGINES = ('native', 'wasm')
VERSIONS = ('previous', 'current')


def counts(row):
    result = row['senseCounts']
    if not result or any(type(v) is not int or v < 0 for v in result.values()) or not sum(result.values()):
        raise ValueError(f'Sense inactive: {result}')
    return Counter(result)


def active_trial(spec, sweep, orbit=False):
    policy, expected, _ = native_policy(False)
    if orbit:
        policy = 'arc' if orbit=='arc' else 'orbit'
    sessions = []
    test = swept_trial if sweep else fixed_trial
    record = test(spec, policy, expected, sessions.append)
    targets = [record] if spec else [*record['records'], record['transitions'], *record['direction_changes']]
    for i, (s, result) in enumerate(zip(sessions, targets, strict=True)):
        if orbit=='arc' and not getattr(s.sense,'arc',False):
            raise ValueError('Inactive Arc controller')
        if orbit and (not s.orbit or not hasattr(s.sense, 'events')):
            raise ValueError('Inactive Orbit controller')
        if len(s.sense.loads) != 4 or not all(map(math.isfinite, s.sense.loads)):
            raise ValueError(f'Invalid wheel force estimates on {s.name}')
        result['senseCounts'] = dict(s.sense.counts)
        counts(result)
        if not spec and i >= len(record['records']):
            del result['senseCounts']
    return record


def stall_check(spec, row):
    # Keep the 125-step failure in the suite. Continue the command another
    # ten seconds in an independent repeat to distinguish a pause from a jam.
    from .drive_server import DT, Session
    s = Session(spec['name'], stair_policy='sense')
    stop = round(row['time_s']/DT)
    digest = sha256()
    xs = []
    for tick in range(stop + round(10/DT) + 1):
        if tick:
            now = (tick-1)*DT
            s.command(dict(speed=spec['speed']), now)
            s.step(now)
        if tick <= stop:
            for v in (s.p.d.qpos, s.p.d.qvel, s.p.d.ctrl):
                digest.update(v.astype('<f8', copy=False).tobytes())
        x = float(s.p.d.qpos[0])
        xs.append(x)
        if s.terminal or x >= spec['goal']:
            break
    if digest.hexdigest() != row['trajectory_sha256']:
        raise ValueError('Stall not reproduced')
    return dict(route=spec['name'], verified_sha256=digest.hexdigest(),
                at_s=row['time_s'], x_m=xs[stop], progress_2_5s_m=xs[stop]-xs[stop-125],
                continued_until_s=tick*DT, end_x_m=xs[-1], max_x_m=max(xs[stop:]),
                terminal=s.terminal, goal_m=spec['goal'])


def offline_probe(spec, force_truth, hub_truth):
    """Offline ablation only. Install observations on this one local instance."""
    from .drive_server import Session
    from .sense_policy import LocalPolicy
    from .traction_policy import observe

    def offline_session(name):
        s = Session(name, stair_policy='sense')
        local = s.sense = LocalPolicy()
        sample = local.sample

        def substitute(*args):
            estimate = sample(*args)
            loads, hubs = observe(s.p)
            if force_truth:
                local.loads = loads
            if hub_truth:
                local.hubs = hubs
            return estimate

        local.sample = substitute
        return s

    row = terrain.offroad(spec, session=offline_session)
    return dict(force_truth=force_truth, hub_truth=hub_truth, **row)


def diagnose(root, workers):
    specs = list(terrain.scenarios())
    index = next(i for i, s in enumerate(specs) if s['name'] == 'quad_54123_cross')
    spec = specs[index]
    with ProcessPoolExecutor(workers) as pool:
        tasks = [pool.submit(offline_probe, spec, f, h) for f in (False, True) for h in (False, True)]
        rows = [t.result() for t in tasks]
    base_run = read(root / 'native.json')['routes'][index]
    if rows[0]['trajectory_sha256'] != base_run['trajectory_sha256']:
        raise ValueError('Read-only observation changed the original trajectory')
    save(root / 'probe.json', dict(route=spec['name'], speed=spec['speed'], alternate=spec['alternate'],
                                   excluded_from_totals=True, rows=rows))


def native_courses(root, workers, orbit=False):
    policy, _, signature = native_policy(False)
    if orbit:
        policy = 'arc' if orbit=='arc' else 'orbit'
    before = signature()
    specs = list(terrain.scenarios())
    with ProcessPoolExecutor(workers) as pool:
        sprint = pool.submit(active_trial, None, False, orbit)
        routes = [pool.submit(active_trial, s, False, orbit) for s in specs]
        sweep = [pool.submit(active_trial, dict(s, speed=i/100), True, orbit)
                 for s in specs if s['name'] in SWEEP for i in range(45, 81, 5)]
        result = dict(routes=[r.result() for r in routes], sprint=sprint.result())
        save(root / 'native.json', dict(result, policy=policy, weights=before))
        save(root / 'sweep-native.json', dict(policy=policy, weights=before, rows=[r.result() for r in sweep]))
    if signature() != before:
        raise ValueError('Native policy changed during evaluation')
    if orbit:
        return
    repeats = [stall_check(s, row) for s, row in zip(specs, result['routes'], strict=True)
               if row['terminal'] == 'stall']
    save(root / 'stalls.json', repeats)


def invoke(root, name, args, payload=None):
    command = ['node', base.HERE / ('test_' + name + '.mjs'), root / 'site', *args]
    return subprocess.check_output(command, env=dict(os.environ, PYTHON=sys.executable),
                                   input=json.dumps(payload) if payload is not None else None, text=True)


def web_course(root, name, policy):
    specs = list(terrain.scenarios()) if name == 'jump_routes' else None
    rows = json.loads(invoke(root, name, ['--policy=' + policy], specs))
    save(root / (name + '.json'), rows)
    print(policy, name, flush=True)


def web_courses(root, workers, policy):
    with ThreadPoolExecutor(workers) as pool:
        tasks = [pool.submit(web_course, root, name, policy)
                 for name in ('jump_routes', 'drive_sprint', 'drive_slopes')]
        tasks.append(pool.submit(nominal.collect_navigator, root, policy=policy))
        for task in tasks:
            task.result()


def nav_jump(root, name):
    engine, label = name.split('_')
    cases = list(impact_eval.varied(impact_eval.SEEDS[label])) if label in impact_eval.SEEDS else None
    args = ['--sense', '--set=' + ('varied' if cases else label)]
    if engine == 'native':
        args.append('--native')
    rows = []
    for raw in invoke(root, 'nav_cross', args, cases).splitlines():
        run = json.loads(raw)
        modes = counts(run)
        landing = run['landing']
        passed = (modes['jump'] > 0 and run['executed'] == 'jump' and run['success'] and run['air']
                  and not run['wheelContact'] and landing['count'] == 1)
        rows.append(dict(passed=passed, domain=run.get('domain', {}), **landing,
                         **{k: run[k] for k in ('challenge', 'pace', 'state', 'action', 'seconds',
                                              'air', 'wheelContact', 'senseCounts', 'executed', 'poseError')},
                         **{k: run['energy'][k] for k in ('batteryJ', 'peakW', 'peak100W', 'overloadJ')}))
    if len(rows) != impact_eval.SUITES[name]:
        raise ValueError('Incomplete navigation test ' + name)
    data = impact_eval.selected(rows)
    print(name, data['summary']['passed'], '/', len(rows), flush=True)
    save(root / 'pairs' / (name + '_current.json'), data)


def nav_crowd(root, engine, suite):
    label, seeds, flags = suite
    args = ['--sense', '--mode=density', '--seeds=' + seeds, *flags]
    if engine == 'native':
        args.append('--native')
    result = invoke(root, 'nav_people', args)
    (root / f'{engine}-{label}.jsonl').write_text(result)
    print(engine, label, flush=True)


def nav_choices(root, engine, sense):
    args = ['--set=demo']
    if engine == 'native':
        args.append('--native')
    if sense:
        args.append('--sense')
    rows = []
    for raw in invoke(root, 'nav_cross', args).splitlines():
        r = json.loads(raw)
        keys = ('challenge', 'state', 'seconds', 'success', 'wheelContact', 'air', 'action')
        if sense:
            counts(r)
            keys += ('executed', 'poseError', 'senseCounts')
        rows.append({k: r[k] for k in keys})
    save(root / f'{engine}-choices.json', rows)


def navigation(root, engine, workers):
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(nav_jump, root, name)
                for name in impact_eval.SUITES if name.startswith(engine + '_')]
        jobs.extend(pool.submit(nav_crowd, root, engine, suite) for suite in base.SUITES)
        jobs.append(pool.submit(nav_choices, root, engine, True))
        for job in jobs:
            job.result()


def previous_web_nav(root, workers):
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(impact_eval.measure, (root/'site', root/'pairs', 'wasm_eval', 'current'))]
        jobs.extend(pool.submit(base.collect_people, root, 'wasm', *suite) for suite in base.SUITES)
        jobs.extend(pool.submit(nav_choices, root, e, False) for e in ENGINES)
        for job in jobs:
            job.result()


def coverage(rows):
    seen = [counts(r) for r in rows]
    return dict(episodes=len(seen), decisions=dict(sum(seen, Counter())),
                episodes_with={m: sum(c[m] > 0 for c in seen) for m in sorted(set().union(*seen))})


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def verified(path, digest):
    if fingerprint(path) != digest:
        raise ValueError(f'Regression reference changed: {path}')
    return read(path)


def choices(root, engine):
    file = f'{engine}-choices.json'
    prior = read(root / 'prior' / file)
    rows = read(root / file)
    expected = ('roll', 'step', 'jump', 'detour', 'detour', 'detour')
    for old, new, action in zip(prior, rows, expected, strict=True):
        if old['challenge'] != new['challenge'] or old['action'] != action or not old['success']:
            raise ValueError('Unexpected comparison course')
        new['matched'] = (new['executed'] == action and new['success']
                          and new['air'] == (action == 'jump') and bool(new['wheelContact']) == (action == 'roll'))
    return dict(previous=prior, current=rows, matched=sum(r['matched'] for r in rows))


def crowd_results(root, engine):
    reference, _ = base.table('crowd.csv')
    previous = base.crowd_report(root / 'prior', engine, reference)
    episodes = []
    for suite, _, _ in base.SUITES:
        for line in (root / f'{engine}-{suite}.jsonl').read_text().splitlines():
            r = json.loads(line)
            if r['mode'] != 'density' or r['engine'] != engine:
                raise ValueError('Wrong navigation controller')
            episodes.append(dict(r, suite=suite, goalX=r['goal']['x'], goalY=r['goal']['y']))
    cases = [r for r in reference if r['engine'] == engine]
    keys = ('suite', 'seed', 'dt', 'challenge', 'kind', 'peopleReact', 'goalX', 'goalY')
    for case, r in zip(cases, episodes, strict=True):
        if any(str(r[k]) != case[k] for k in keys):
            raise ValueError('Unpaired crowd evaluation')
    near = min(episodes, key=lambda r: r['minGap'])
    current = dict(
        episodes=len(episodes), arrived_stopped=sum(r['success'] for r in episodes),
        collisions=sum(r['state'] == 'collision' for r in episodes),
        min_pedestrian_gap_m=near['minGap'], min_static_gap_m=min(r['staticGap'] for r in episodes),
        closest={k: near[k] for k in ('suite', 'kind', 'seed', 'closestAt')},
        mean_seconds=round(mean(r['seconds'] for r in episodes), 4),
        max_final_pose_error_m=max(r['poseError'] for r in episodes),
        max_goal_error_m=max(r['error'] for r in episodes),
        envelope_ok=sum(r['envelopeOK'] for r in episodes),
        failures=[{k: r[k] for k in ('suite', 'seed', 'kind', 'state', 'clearance', 'envelopeOK')}
                  for r in episodes if not (r['success'] and r['envelopeOK'])])
    return dict(previous=previous, current=current, sense=coverage(episodes))


def reduction(rows, reference):
    # Compare matched completions only. A fall should not count as saving power.
    selected = [i for i, r in enumerate(rows) if r['passed']]
    if any((a['challenge'], a['pace']) != (b['challenge'], b['pace']) or not b['success']
           for a, b in zip(rows, reference, strict=True)):
        raise ValueError('Unmatched jump power reference')
    report = dict(matched=len(selected), means={})
    if selected:
        for key in ('batteryJ', 'peakW', 'peak100W'):
            old, new = (mean(group[i][key] for i in selected) for group in (reference, rows))
            report['means'][key] = dict(baseline=old, current=new, reduction_pct=100*(1-new/old))
    return report


def jump_results(root):
    archive = verified(base.HERE / 'results/jump_impact/paired.json', PAIRS)
    power = verified(base.HERE / 'results/jump_power/paired.json', POWER_PAIRS)
    groups, savings = {}, {}
    for name, total in impact_eval.SUITES.items():
        pair = Path('pairs') / f'{name}_current.json'
        previous = read(root / 'prior' / pair)['rows']
        current = read(root / pair)['rows']
        if previous != archive[name]['current']['rows'] or len(current) != total:
            raise ValueError('Stale or incomplete jumps ' + name)
        for a, b in zip(previous, current, strict=True):
            if any(a[k] != b[k] for k in ('challenge', 'pace', 'domain')):
                raise ValueError('Unpaired jump ' + name)
        groups[name] = dict(
            previous=impact_eval.selected(previous)['summary'],
            current=impact_eval.selected(current)['summary'], sense=coverage(current),
            max_final_pose_error_m=max(r['poseError'] for r in current),
            failures=[dict(index=i, **row) for i, row in enumerate(current)
                      if not row['passed'] or row['settleS'] >= .4])
        engine, label = name.split('_')
        if label == 'eval':
            savings[engine] = {v: reduction(rows, power[engine]['previous']['rows'])
                               for v, rows in zip(VERSIONS, (previous, current))}
    return groups, dict(reference='6ba68d1', sha256=POWER_PAIRS, **savings)


def web_records(root, policy):
    return dict(routes=read(root / 'jump_routes.json'), sprint=read(root / 'drive_sprint.json'),
                terrain=read(root / f'navigator-{policy}.json'),
                slopes=read(root / 'drive_slopes.json')['observations'])


def web_results(root, archive):
    old, new = web_records(root / 'prior', 'delta'), web_records(root, 'sense')
    if old['terrain'] != [r['current'] for r in archive['navigator_pair']['rows']]:
        raise ValueError('Delta Navigator results changed')
    if old['sprint']['records'][-1] != archive['wasm_full_grip']['record']:
        raise ValueError('Archived Delta 5 m/s test changed')
    specs = list(terrain.scenarios())
    groups = {}
    for (a, _, before), (b, raw, after) in zip(terrain.records(old, specs), terrain.records(new, specs), strict=True):
        if a != b:
            raise ValueError('Different WASM conditions')
        kind, name, speed, alternate = a
        groups.setdefault(kind, []).append(dict(route=name, speed=speed, alternate=alternate,
                                                previous=before, current=after, senseCounts=dict(counts(raw))))
    result = {}
    for kind, size in dict(route=40, sprint=5, terrain=48, slopes=16).items():
        rows = groups[kind]
        if len(rows) != size:
            raise ValueError('Incomplete WASM test ' + kind)
        item = dict(sense=coverage(rows), rows=rows)
        for key in VERSIONS:
            item[key] = dict(passed=sum(r[key]['passed'] for r in rows))
            if kind in ('terrain', 'slopes'):
                item[key]['within_10pct'] = sum(r[key]['within_10pct'] for r in rows)
            if kind == 'terrain':
                item[key]['active4'] = sum(r[key]['active_edges'] == 4 and r[key]['passed'] for r in rows)
        result[kind] = item
    return result


def report(root):
    archive = verified(SENSE.previous, SENSE.previous_sha256)
    policy = read(root / 'site/controller.json').get('gripSense')
    if not policy or policy != read(SENSE.web_weights):
        raise ValueError('Stale web policy')
    paired = native_pair(root, list(terrain.scenarios()), SENSE)
    sweep = sweep_pair(root, paired)
    for key, current in (('native_pair', paired), ('native_sweep', sweep)):
        if [r['previous'] for r in current['rows']] != [r['current'] for r in archive[key]['rows']]:
            raise ValueError('Native baseline mismatch ' + key)
        # Compare physical metrics and trajectory hashes, excluding diagnostics
        # that only exist in Sense. Counters are audited separately below.
        for row in current['rows']:
            row['identical'] = row['previous'] == {k: v for k, v in row['current'].items()
                                                    if k != 'senseCounts'}
        current['identical'] = sum(r['identical'] for r in current['rows'])
    data = read(root / 'native.json')
    paired['stalls'] = read(root / 'stalls.json')
    paired['failures'] = [dict(route=spec['name'], state=r['terminal'], x_m=r['x'], goal_m=spec['goal'])
                          for spec, r in zip(terrain.scenarios(), data['routes'], strict=True)
                          if r['terminal'] != 'finish']
    for row, raw in zip(paired['rows'], data['routes'] + data['sprint']['records'], strict=True):
        row['senseCounts'] = dict(counts(raw))
    paired['sense'] = coverage(paired['rows'])
    sweep['sense'] = coverage([r['current'] for r in sweep['rows']])
    jumps, savings = jump_results(root)
    bundle = (root / 'site/drive_adapter.js').read_text()
    tokens = set(re.findall(r'\?v=([a-f0-9]{12})', bundle))
    if len(tokens) != 1:
        raise ValueError('Missing or inconsistent WASM build ID')
    results = dict(
        reference=SENSE.reference, reference_sha256=SENSE.previous_sha256,
        previous='Delta', current='Sense', web_build=tokens.pop(), web_policy_sha256=fingerprint(SENSE.web_weights),
        native_pair=paired, native_sweep=sweep, wasm=web_results(root, archive),
        crowd={e: crowd_results(root, e) for e in ENGINES}, jump=jumps, jump_savings=savings,
        choices={e: choices(root, e) for e in ENGINES},
        offline_diagnostic=read(root / 'probe.json'))
    save(SENSE.results / 'regression.json', results)
    print('Native', paired['passed'], sweep['current'])
    print('WASM', {k: v['current'] for k, v in results['wasm'].items()})
    for e in ENGINES:
        print('Pedestrians', e, results['crowd'][e]['current'])
    for k, pair in jumps.items():
        print(k, pair['current'])


class TestSenseRegression(unittest.TestCase):
    """Check the measured scope and counters without assuming success."""

    @classmethod
    def setUpClass(cls):
        cls.data = read(SENSE.results / 'regression.json')

    def test_policies(self):
        self.assertEqual(self.data['native_pair']['current'], native_policy(False)[2]())
        self.assertEqual(self.data['native_pair']['previous'], delta_signatures())
        self.assertEqual(self.data['web_policy_sha256'], fingerprint(SENSE.web_weights))
        self.assertEqual(self.data['reference_sha256'], fingerprint(SENSE.previous))

    def test_coverage(self):
        for key, n in (('native_pair', 45), ('native_sweep', 48)):
            pair = self.data[key]
            rows = pair['rows']
            self.assertEqual(len(rows), n)
            seen = [r['current'] for r in rows] if key == 'native_sweep' else rows
            self.assertEqual(coverage(seen), pair['sense'])
        for group in self.data['wasm'].values():
            self.assertEqual(coverage(group['rows']), group['sense'])
        for engine in ENGINES:
            crowd = self.data['crowd'][engine]
            self.assertEqual(crowd['sense']['episodes'], 100)
            self.assertGreater(crowd['sense']['episodes_with']['avoid'], 0)
            self.assertEqual(len(self.data['choices'][engine]['current']), 6)

    def test_offline_probe_is_separate(self):
        probe = self.data['offline_diagnostic']
        self.assertTrue(probe['excluded_from_totals'])
        cases = {(r['force_truth'], r['hub_truth']): r for r in probe['rows']}
        self.assertEqual(len(cases), 4)
        rows = [r for r in self.data['native_pair']['rows'] if r['route'] == probe['route']]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['current']['trajectory_sha256'], cases[False, False]['trajectory_sha256'])

    def test_jump_energy_denominators(self):
        for name, n in impact_eval.SUITES.items():
            group = self.data['jump'][name]
            self.assertEqual(group['sense']['episodes'], n)
            self.assertLessEqual(group['current']['passed'], group['sense']['episodes_with']['jump'])
            self.assertEqual(n - group['current']['settled'], len(group['failures']))
        for engine in ENGINES:
            for version in VERSIONS:
                results = self.data['jump'][engine + '_eval'][version]
                savings = self.data['jump_savings'][engine][version]
                self.assertEqual(savings['matched'], results['passed'])
                for k, v in savings['means'].items():
                    self.assertAlmostEqual(v['current'], results[k]['mean'])
                    self.assertAlmostEqual(v['reduction_pct'], 100*(1-v['current']/v['baseline']))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--stage', choices=('prior', 'native', 'web', 'diagnose', 'report', 'all'), default='all')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    root = args.dest.resolve()
    prior = root / 'prior'
    (prior / 'pairs').mkdir(parents=True, exist_ok=True)
    if args.stage in ('prior', 'all'):
        build(prior / 'site')
        do_prior(prior, args.workers, SENSE)
        previous_web_nav(prior, args.workers)
        web_courses(prior, args.workers, 'Delta')
    if args.stage in ('native', 'all'):
        for fname in ('previous.json', 'sweep-previous.json'):
            shutil.copy2(prior / fname, root / fname)
        native_courses(root, args.workers)
        navigation(root, 'native', args.workers)
    if args.stage in ('web', 'all'):
        build(root / 'site')
        web_courses(root, args.workers, 'Sense')
        navigation(root, 'wasm', args.workers)
    if args.stage in ('diagnose', 'all'):
        diagnose(root, args.workers)
    if args.stage in ('report', 'all'):
        report(root)


if __name__ == '__main__':
    main()
