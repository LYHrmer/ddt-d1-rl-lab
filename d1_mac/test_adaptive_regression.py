"""Re-run nominal, pedestrian and jump suites for the stair policy release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from . import impact_eval, test_power_regression as nominal
from .drive_build import build
from .test_power_regression import base, terrain

PAIRS = 'c6e96a1e8a58a50d5f1fabd36aea680e1007f364e59133e1e91efeddfd26e655'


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workdir', type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--reference', choices=('e3f47f0','09c27a4','d90ff48','4d2b129'), default='e3f47f0')
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    root = args.workdir.resolve()
    specs = list(terrain.scenarios())
    if not args.summarize_only:
        cache = root / 'pairs'
        cache.mkdir(parents=True, exist_ok=True)
        build(root / 'site')
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(base.collect, root, e, specs) for e in base.ENGINES]
            jobs.append(pool.submit(nominal.collect_navigator, root))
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
    if args.reference in ('09c27a4','d90ff48','4d2b129'):
        previous = base.HERE / 'results' / nominal.REFERENCES[args.reference] / 'regression.json'
        prior = json.loads(previous.read_text())['jump']
        prior.pop('matched_release',None)
        if prior != jump:
            raise ValueError(f'Jump data differs from {args.reference}')
        jump['matched_release'] = args.reference
    report['jump'] = jump
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(jump['exact_trials'], 'exact jump matches')


if __name__ == '__main__':
    main()
