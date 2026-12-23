"""Compare pre-contact rear lift on risers two and three against the frozen fast policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import fast_audit as fast
from .d435_run import digest, trial
from .mixed_eval import write_csv
from .random_audit import scene

BASELINE = Path(__file__).parent/'results/fast/timing.npz'
SEED = 83591
PROBES = (764, 1710)


def cases(scope='all'):
    """Preserve the published case IDs even when the two suites run separately."""
    if scope not in ('all', 'history', 'fresh'):
        raise ValueError(scope)
    prior = list(fast.cases(confirm=True))
    if scope != 'fresh':
        for i, (source, *params) in enumerate(prior, 1):
            yield i, ('old_'+source, *params)
    if scope != 'history':
        yield from enumerate(fast.sampled(SEED), len(prior)+1)


def archived():
    """Load matching baseline records only. Rerun both arms for the two demo cases."""
    folder = BASELINE.parent
    hashes = {
        'episodes.csv': '750f2609a0ccf8259ede0babcc7603d274838a6c8962106e9a243c23dd3639ac',
        'risers.csv': 'cfc1ffc4ca8d10207da15831defa9022bc88dbce256f4ccd743416bb3a9ec14e',
    }
    if not all((folder/name).is_file() for name in (*hashes, 'summary.json')):
        return {}
    info = json.loads((folder/'summary.json').read_text())
    if (info['after_sha256'] != digest(BASELINE) or info['mujoco'] != mj.__version__
            or info['numpy'] != np.__version__
            or any(digest(folder/name) != sha for name, sha in hashes.items())):
        return {}

    def rows(name):
        with (folder/name).open(newline='') as f:
            for row in csv.DictReader(f):
                if row['mode'] != 'after':
                    continue
                for key, value in row.items():
                    if key not in ('mode', 'source', 'split', 'missed_steps') and not key.endswith('_times_ms'):
                        row[key] = json.loads(value) if value else None
                yield row

    cache = {r['case']: (r, []) for r in rows('episodes.csv')}
    for step in rows('risers.csv'):
        cache[step['case']][1].append(step)
    for i, case in enumerate(fast.cases(confirm=True), 1):
        row, steps = cache[i]
        if (tuple(row[k] for k in ('source', 'speed', 'offset', 'seed', 'start')) != case
                or [s['step'] for s in steps] != [1, 2, 3, 4]):
            raise ValueError(f'Archived scenario mismatch at {i}')
    for i in PROBES:
        del cache[i]
    return cache


def paired(job):
    index, case, weights, baseline = job
    reused = baseline is not None
    if not reused:
        _, speed, offset, seed, start = case
        baseline = trial(scene(offset), BASELINE, seed, speed, start, 'before')[:2]
    # Supply the before records explicitly so fast.paired never loads its older baseline.
    pair, rows, steps = fast.paired((index, case, weights, baseline))
    pair['archived_before'] = int(reused)
    for key in fast.MEASURES:
        pair['delta_'+key] = pair['after_'+key]-pair['before_'+key]
    pair['both_higher'] = int(all(pair[f'delta_rear{i}_pre_mm'] > 0 for i in (2, 3)))
    pair['both_longer'] = int(all(pair[f'delta_rear{i}_command_air_ms'] > 0 for i in (2, 3)))
    return pair, rows, steps


def quantiles(values):
    q = np.percentile(values, [0, 5, 25, 50, 75, 95, 100])
    return dict(zip(('min', 'p05', 'p25', 'median', 'p75', 'p95', 'max'), q.tolist()),
                mean=float(np.mean(values)))


def summarize(pairs):
    """All attempts count. Take percentiles of paired differences, not differences of percentiles."""
    stats = fast.summarize(pairs)
    stats['delta'] = {}
    for key in fast.MEASURES:
        for mode in ('before', 'after'):
            stats[mode][key] = quantiles([p[mode+'_'+key] for p in pairs])
        delta = np.array([p['delta_'+key] for p in pairs])
        stats['delta'][key] = dict(**quantiles(delta), raised=int((delta > 0).sum()),
                                   unchanged=int((delta == 0).sum()), lower=int((delta < 0).sum()))
    for key in ('both_higher', 'both_longer'):
        stats[key] = sum(p[key] for p in pairs)
        stats[key+'_rate'] = stats[key]/len(pairs)
    return stats


def audit(out, weights, jobs, scope='all'):
    out.mkdir(parents=True, exist_ok=True)
    hashes = digest(BASELINE), digest(weights)
    cache = {} if scope == 'fresh' else archived()
    suite = list(cases(scope))
    pairs, episodes, risers, probes = [], [], [], {}
    print(f'{len(suite)} pairs, {len(cache)} archived baselines', flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = ((i, case, weights, cache.get(i)) for i, case in suite)
        for pair, rows, steps in pool.map(paired, tasks):
            pairs.append(pair)
            episodes.extend(rows)
            risers.extend(steps)
            if len(pairs)%100 == 0:
                print(f'{len(pairs)}/{len(suite)} pairs', flush=True)
            if pair['case'] in PROBES:
                probes['case'+str(pair['case'])] = dict(pair=pair, episodes=rows, risers=steps)
    if hashes != (digest(BASELINE), digest(weights)):
        raise RuntimeError('Weights changed during the paired audit')

    write_csv(out/'pairs.csv', pairs)
    write_csv(out/'episodes.csv', episodes)
    write_csv(out/'risers.csv', risers)
    with (out/'failures.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(row for row in episodes if not row['active_pass'])

    stats = dict(scope=scope, before_sha256=hashes[0], after_sha256=hashes[1],
                 archived_before=len(cache), mujoco=mj.__version__, numpy=np.__version__)
    groups = {}
    if scope != 'fresh':
        old = [p for p in pairs if p['split'] == 'history']
        groups.update(history=old, history_fast=[p for p in old if p['speed'] >= .75],
                      history_standard=[p for p in old if p['speed'] < .75])
    if scope != 'history':
        stats['holdout_seed'] = SEED
        stats['strata'] = {name: dict(count=n, speed_m_s=[lo, hi]) for name, n, lo, hi in fast.STRATA}
        for name in stats['strata']:
            groups[name] = [p for p in pairs if p['split'] == name]
        groups['fresh_mix'] = groups['fast']+groups['standard']
        stats['fresh_mix_fast_fraction'] = len(groups['fast'])/len(groups['fresh_mix'])
    for name, group in groups.items():
        s = stats[name] = summarize(group)
        print(name, len(group), 'both higher', s['both_higher'], 'active and parked',
              s['before']['active_pass'], '->', s['after']['active_pass'], flush=True)
    for name, data in {'summary': stats, **probes}.items():
        (out/f'{name}.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    subset = parser.add_mutually_exclusive_group()
    for name in ('fresh', 'history'):
        subset.add_argument(f'--{name}-only', dest='scope', action='store_const', const=name)
    parser.set_defaults(scope='all')
    args = parser.parse_args()
    audit(args.out, args.weights, args.jobs, args.scope)
