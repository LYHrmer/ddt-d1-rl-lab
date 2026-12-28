"""Re-run nominal, pedestrian and jump suites for the stair policy release.

python -m d1_mac.test_adaptive_regression .mac-cache/settle --reference b0ebefa \
    --native-stair-policy settle --full-grip Settle --jump-savings --workers 2
python -m d1_mac.test_adaptive_regression .mac-cache/effect --reference 6aef55b \
    --native-stair-policy effect --full-grip Effect --jump-savings --workers 4
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from statistics import mean
import subprocess

from . import impact_eval, test_power_regression as nominal
from .drive_build import build
from .test_power_regression import base, terrain

PAIRS = 'c6e96a1e8a58a50d5f1fabd36aea680e1007f364e59133e1e91efeddfd26e655'
POWER_PAIRS = '9a61cd2ed0894e42d10bec5234167382f6e0a4dd5d61d0bbefdcdcc6dd874024'
NATIVE_POLICIES = {'settle': 'Settle', 'effect': 'Effect'}
WEB_LAYERS = ('Margin', 'Phase', 'Settle', 'Effect', 'Conditional', 'Horizon', 'Blend', 'Chain', 'Delta')


def native_signature(policy='settle'):
    name = NATIVE_POLICIES[policy]
    module = import_module('.grip_' + policy, __package__)
    return dict(policy=name, sha256=module.signatures())


def native_session(*args, policy, **kwargs):
    """Check the exact controller class on every run, including subclass releases."""
    from .drive_server import Session
    expected = getattr(import_module('.grip_' + policy, __package__), NATIVE_POLICIES[policy])
    s = Session(*args, stair_policy=policy, **kwargs)
    if type(s.grip) is not expected:
        raise ValueError(f'Native course {s.name} did not load {expected.__name__}')
    return s


def save_native(root, records, signature):
    if signature != native_signature(signature['policy'].lower()):
        raise ValueError('Native weights changed during evaluation')
    (root / 'native.json').write_text(json.dumps(dict(records, stair_controller=signature), allow_nan=False))


def collect_native(root, specs, policy):
    signature = native_signature(policy)
    records = terrain.native(specs, session=partial(native_session, policy=policy))
    save_native(root, records, signature)


def collect_full_grip(root, policy=None):
    """Repeat the 5 m/s trial with the requested stair controller and its dependencies."""
    cmd = ['node', base.HERE / 'test_drive_sprint.mjs', root / 'site', '--full-grip']
    if policy:
        cmd.append('--policy=' + policy)
    (root / 'full-grip.json').write_bytes(subprocess.check_output(cmd))


def full_grip_report(root, policy):
    extra = json.loads((root / 'full-grip.json').read_text())
    flat = json.loads((root / 'wasm.json').read_text())['sprint']
    if extra['policy'] != policy:
        raise ValueError(f'Expected {policy}, loaded {extra["policy"]}')
    if any(extra[k] != flat[k] for k in ('controller_sha256', 'sample_hz', 'cruise_s')):
        raise ValueError('Controller or timing differs between paired sprints')
    # Both logs could be from the same stale site in a resumed regression.
    payload = (root / 'site/controller.json').read_bytes()
    if sha256(payload).hexdigest() != extra['controller_sha256']:
        raise ValueError('Sprint logs do not match the evaluated site')
    if policy in WEB_LAYERS:
        site = json.loads(payload)
        for layer in WEB_LAYERS[:WEB_LAYERS.index(policy) + 1]:
            weights = json.loads((base.HERE / f'results/grip_{layer.lower()}_web/policy.json').read_text())
            if site.get('grip' + layer) != weights:
                raise ValueError(f'Site does not contain the released {layer} weights')
    cruise = next(r for r in flat['records'] if r['target_mps'] == 5)
    if extra['record'] != cruise:
        raise ValueError('Enabling the stair controller altered the 5 m/s flat trial')
    return dict(extra, exact_match=True)


def jump_report(root):
    path = Path('results/jump_impact/paired.json')
    raw = (base.HERE / path).read_bytes()
    if sha256(raw).hexdigest() != PAIRS:
        raise ValueError('Unexpected e3f47f0 jump reference')
    previous = json.loads(raw)
    groups = {}
    for name, size in impact_eval.SUITES.items():
        data = json.loads((root / 'pairs' / f'{name}_current.json').read_text())
        if len(data['rows']) != size or data != previous[name]['current']:
            raise ValueError(f'{name} differs from archived jump results')
        groups[name] = data['summary']
    return dict(reference=f'e3f47f0:d1_mac/{path}', sha256=PAIRS,
                exact_trials=sum(impact_eval.SUITES.values()), groups=groups)


def jump_savings(root):
    """Compare current nominal jumps with the archived pre-power gait."""
    path = Path('results/jump_power/paired.json')
    raw = (base.HERE / path).read_bytes()
    if sha256(raw).hexdigest() != POWER_PAIRS:
        raise ValueError('Unexpected f791951 power reference')
    prior = json.loads(raw)
    result = dict(reference=f'f791951:d1_mac/{path}', sha256=POWER_PAIRS,
                  policy='6ba68d1', group='previous',
                  scope='Same 24 nominal challenge and pace pairs in both engines. '
                        'Full episodes, simulated battery estimates. Percent reduction of means '
                        'relative to the archived 6ba68d1 gait before power allocation.')
    for engine in base.ENGINES:
        before = prior[engine]['previous']['rows']
        now = root / 'pairs' / f'{engine}_eval_current.json'
        after = json.loads(now.read_text())['rows']
        if len(before) != 24:
            raise ValueError('Expected 24 nominal jumps')
        for old, new in zip(before, after, strict=True):
            if (not old['success'] or not new['passed'] or new['domain']
                    or any(old[k] != new[k] for k in ('challenge', 'pace'))):
                raise ValueError(f'Unmatched jump case {engine} {old["challenge"]}')
        metrics = {}
        for field in ('batteryJ', 'peakW', 'peak100W'):
            a, b = (mean(r[field] for r in rows) for rows in (before, after))
            metrics[field] = dict(baseline=a, current=b, reduction_pct=100 * (1 - b / a))
        result[engine] = dict(matched=len(before), means=metrics)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workdir', type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--reference', choices=nominal.STAIR_REFERENCES, default='e3f47f0')
    parser.add_argument('--native-stair-policy', choices=NATIVE_POLICIES,
                        help='Require the experimental native stair controller on all 45 fixed trials')
    parser.add_argument('--full-grip', metavar='POLICY', help='Also test the named stair controller at 5 m/s')
    parser.add_argument('--jump-savings', action='store_true', help='Compare nominal jumps with the pre-power gait')
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    root = args.workdir.resolve()
    specs = list(terrain.scenarios())
    if not args.summarize_only:
        cache = root / 'pairs'
        cache.mkdir(parents=True, exist_ok=True)
        build(root / 'site')
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(collect_native, root, specs, args.native_stair_policy)
                    if e == 'native' and args.native_stair_policy
                    else pool.submit(base.collect, root, e, specs) for e in base.ENGINES]
            jobs.append(pool.submit(nominal.collect_navigator, root))
            if args.full_grip:
                jobs.append(pool.submit(collect_full_grip, root, args.full_grip))
            jobs.extend(pool.submit(impact_eval.measure, (root / 'site', cache, name, 'current'))
                        for name in impact_eval.SUITES)
            jobs.extend(pool.submit(base.collect_people, root, e, *suite)
                        for suite in base.SUITES for e in base.ENGINES)
            for job in jobs:
                job.result()
    jump = jump_report(root)
    nominal.summarize(root, specs, args.reference)
    path = root / 'regression.json'
    report = json.loads(path.read_text())
    if args.reference != 'e3f47f0':
        previous = base.HERE / 'results' / nominal.REFERENCES[args.reference] / 'regression.json'
        prior = json.loads(previous.read_text())['jump']
        prior.pop('matched_release',None)
        if prior != jump:
            raise ValueError(f'Jump data differs from {args.reference}')
        jump['matched_release'] = args.reference
    report['jump'] = jump
    native_controller = json.loads((root / 'native.json').read_text()).get('stair_controller')
    if args.native_stair_policy or native_controller:
        policy = args.native_stair_policy or native_controller['policy'].lower()
        if native_controller != native_signature(policy):
            raise ValueError(f'Native logs do not match {policy}')
        report['native_stair_controller'] = native_controller
    if args.full_grip:
        report['wasm_full_grip'] = full_grip_report(root, args.full_grip)
    if args.jump_savings:
        report['jump_savings'] = jump_savings(root)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(jump['exact_trials'], 'exact jump matches')


if __name__ == '__main__':
    main()
