"""Paired D435 stair regression and stratified independent speed audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .d435_run import digest, trial
from .mixed_eval import write_csv
from .random_audit import cases as history, scene

BASELINE = Path(__file__).parent/'results/randomized/timing.npz'
SEED = 76453
CONFIRM_SEED = 76497
PROBE = 764
STRATA = (('fast', 360, .75, .80), ('standard', 240, .45, .75))
FLAGS = ('park_pass', 'active_pass', 'second_active', 'second_rear_active',
         'third_active', 'third_rear_active')
MEASURES = ('rear2_command_air_ms', 'rear2_pre_mm', 'rear3_command_air_ms', 'rear3_pre_mm')


def cases(confirm=False):
    yield from history(True)
    if confirm:
        for label, *params in sampled(SEED):
            yield ('dev_'+label, *params)
    yield from sampled(CONFIRM_SEED if confirm else SEED)


def sampled(seed):
    rng = np.random.default_rng(seed)
    for label, count, low, high in STRATA:
        for i in range(count):
            speed = float(rng.uniform(low, high))
            distance = float(rng.uniform(1.65, 2.35))
            yield label, speed, 0., 41+i%3, 2.-distance


def archived():
    """Reuse only the previous policy's published trajectories on a matching runtime."""
    folder = BASELINE.parent
    if not all((folder/name).is_file() for name in ('summary.json', 'episodes.csv', 'risers.csv')):
        return {}
    metadata = json.loads((folder/'summary.json').read_text())
    if (metadata['after_sha256'] != digest(BASELINE) or metadata['mujoco'] != mj.__version__
            or metadata['numpy'] != np.__version__):
        return {}
    checksums = {
        'episodes.csv': '298da67d67159d92b3fdf4b0ca73e0a3f70f1a10a66d221b18128e285d7712d9',
        'risers.csv': '7d068a9abefa3c74b97c2618da35ebc1d9761ba45f862c5de4c031cdfb0e970c',
    }
    if any(digest(folder/name) != sha for name, sha in checksums.items()):
        return {}

    def rows(name):
        with (folder/name).open(newline='') as f:
            for row in csv.DictReader(f):
                if row['mode'] == 'after':
                    for key, value in row.items():
                        if key not in ('mode', 'source', 'split', 'missed_steps') and not key.endswith('_times_ms'):
                            row[key] = json.loads(value) if value else None
                    yield row

    cache = {r['case']: (r, []) for r in rows('episodes.csv')}
    for r in rows('risers.csv'):
        cache[r['case']][1].append(r)
    for i, case in enumerate(history(True), 1):
        row, steps = cache[i]
        if (tuple(row[k] for k in ('source', 'speed', 'offset', 'seed', 'start')) != case
                or [s['step'] for s in steps] != [1, 2, 3, 4]):
            raise ValueError(f'Archived scenario mismatch at {i}')
    del cache[PROBE]  # Always repeat both policies on the reported failure.
    return cache


def paired(job):
    index, (source, speed, offset, seed, x), weights, baseline = job
    split = source if source in ('fast', 'standard') else 'history'
    if source.startswith('dev_'):
        split = 'diagnostic'
    case = dict(case=index, split=split, source=source, speed=speed, distance_m=2.+offset-x,
                offset=offset, start=x, seed=seed)
    pair = dict(case, archived_before=int(baseline is not None))
    episodes, risers = [], []
    for mode, path in [('before', BASELINE), ('after', weights)]:
        if mode == 'before' and baseline is not None:
            result, steps = baseline
            # Older CSVs predate synchronized support, edge timestamps and roll.
            # Preserve missing values explicitly when mixed with new rollouts.
            result = {'max_roll_deg': None, **result}
            empty = {side+'_'+key: None for side in ('front', 'rear')
                     for key in ('edge_ms', 'support_ms')}
            steps = [{**empty, **s} for s in steps]
        else:
            result, steps, _ = trial(scene(offset), path, seed, speed, x, mode)
        row = {**result, **case, 'mode': mode}
        row['missed_steps'] = ' '.join(str(s['step']) for s in steps if not s['active'])
        for label, number in [('second', 2), ('third', 3)]:
            step = steps[number-1]
            row[label+'_active'] = step['active']
            row[label+'_rear_active'] = step['rear_active']
            for measure in ('command_air_ms', 'pre_mm'):
                row[f'rear{number}_{measure}'] = step['rear_'+measure]
        episodes.append(row)
        risers.extend({**step, **case, 'mode': mode} for step in steps)
        for key in (*FLAGS, *MEASURES, 'steps_active'):
            pair[mode+'_'+key] = row[key]
    return pair, episodes, risers


def summarize(pairs):
    stats = dict(trials=len(pairs))
    for mode in ('before', 'after'):
        counts = {key: sum(p[mode+'_'+key] for p in pairs) for key in (*FLAGS, 'steps_active')}
        counts['rates'] = {key: counts[key]/len(pairs) for key in FLAGS}
        for key in MEASURES:
            values = [p[mode+'_'+key] for p in pairs]
            counts[key] = dict(zip(('min', 'p05', 'median'), np.percentile(values, [0, 5, 50]).tolist()))
        stats[mode] = counts
    for key in FLAGS:
        changes = [p['after_'+key]-p['before_'+key] for p in pairs]
        stats[key] = dict(gained=changes.count(1), lost=changes.count(-1))
    return stats


def audit(out, weights, jobs, confirm=False):
    out.mkdir(parents=True, exist_ok=True)
    hashes = digest(BASELINE), digest(weights)
    cache = archived()
    suite = list(cases(confirm))
    pairs, episodes, risers = [], [], []
    print(f'{len(suite)} pairs, {len(cache)} archived baselines', flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = ((i, case, weights, cache.get(i)) for i, case in enumerate(suite, 1))
        for pair, rows, steps in pool.map(paired, tasks):
            pairs.append(pair)
            episodes.extend(rows)
            risers.extend(steps)
            if len(pairs)%100 == 0:
                print(f'{len(pairs)}/{len(suite)} pairs', flush=True)
            if pair['case'] == PROBE:
                probe = dict(pair=pair, episodes=rows, risers=steps)
                print(f'Case {PROBE}', pair, flush=True)
    if hashes != (digest(BASELINE), digest(weights)):
        raise RuntimeError('Weights changed during the paired audit')

    write_csv(out/'pairs.csv', pairs)
    write_csv(out/'episodes.csv', episodes)
    write_csv(out/'risers.csv', risers)
    with (out/'failures.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(row for row in episodes if not row['active_pass'])

    stats = dict(before_sha256=hashes[0], after_sha256=hashes[1], holdout_seed=CONFIRM_SEED if confirm else SEED,
                 archived_before=len(cache), mujoco=mj.__version__, numpy=np.__version__,
                 strata={name: dict(count=n, speed_m_s=[lo, hi]) for name, n, lo, hi in STRATA})
    groups = {s: [p for p in pairs if p['split'] == s] for s in ('history', 'fast', 'standard')}
    if confirm:
        stats['diagnostic_seed'] = SEED
        groups['diagnostic'] = [p for p in pairs if p['split'] == 'diagnostic']
    # The 60% fast mixture is a stress test, not a uniform-speed success rate.
    groups['fresh_mix'] = groups['fast'] + groups['standard']
    stats['fresh_mix_fast_fraction'] = len(groups['fast'])/len(groups['fresh_mix'])
    for split, subset in groups.items():
        stats[split] = summarize(subset)
        print(split, stats[split], flush=True)
    for name, data in [('summary', stats), ('case764', probe)]:
        (out/f'{name}.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--confirm', action='store_true', help='Separate the slope fitting suite and test a new holdout')
    args = parser.parse_args()
    audit(args.out, args.weights, args.jobs, args.confirm)
