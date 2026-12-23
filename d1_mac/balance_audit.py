"""Evaluate D1 axle support, velocity fluctuations and intermediate-speed pitch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import advance_audit as advance, smooth_audit as smooth
from .clear_audit import distribution
from .d435_run import digest
from .mixed_eval import write_csv

ROOT = Path(__file__).parent/'results/advance'
BASELINE = ROOT/'advance.npz'
SEED = 251406
BANDS = advance.BANDS
PROBE = advance.PROBE
metadata = advance.metadata
measure = advance.measure


def cases(regression=False):
    """Do not weight the separate focus sample twice in the fresh mid-speed band."""
    if regression:
        for older, source in ((False, 'prior480'), (True, 'prior1622')):
            for i, spec in advance.cases(older):
                yield i, (source, *spec[1:])
        return
    rng = np.random.default_rng(SEED)
    i, n = 5014, 40
    for label, lo, hi in BANDS:
        for seed in (41, 42, 43):
            speeds = lo+(hi-lo)*(np.arange(n)+rng.random(n))/n
            starts = .35-.70*(rng.permutation(n)+rng.random(n))/n
            for v, x in zip(speeds, starts):
                yield i, (label, float(v), 0., seed, float(x))
                i += 1


def _before(case):
    return measure(BASELINE, metadata(*case), 'before')


def fingerprint():
    return dict(seed=SEED, before_sha256=digest(BASELINE), mujoco=mj.__version__,
                numpy=np.__version__, window_ms=advance.WINDOW_MS, delay_ms=advance.DELAY_MS)


def cache_baseline(path, jobs):
    """Parallelize the fresh baseline with training without using its results for selection."""
    config = fingerprint()
    suite = list(cases())
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for result in pool.map(_before, suite):
            rows.append(result)
            if len(rows)%40 == 0:
                print(f'{len(rows)}/{len(suite)} baseline', flush=True)
    if fingerprint() != config:
        raise RuntimeError('Baseline changed during rollout')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(config=config, rows=rows), allow_nan=False)+'\n')


def cached(path, suite):
    src = json.loads(path.read_text())
    if src['config'] != fingerprint() or len(src['rows']) != len(suite):
        raise ValueError('Incompatible baseline cache')
    archive = {}
    info = dict(source='fresh', sha256={path.name:digest(path)}, checked=[])
    for case, records in zip(suite, src['rows']):
        meta = metadata(*case)
        row, steps, _ = records
        if [r['step'] for r in steps] != [1, 2, 3, 4] or any(
                r['mode'] != 'before' or any(r[k] != v for k, v in meta.items())
                for r in (row, *steps)):
            raise ValueError(f"Incorrect approach in baseline cache for {meta['case']}")
        archive[case[0]] = tuple(records)
    for label, *_ in BANDS:
        case = next(c for c in suite if c[1][0] == label)
        if _before(case) != archive[case[0]]:
            raise ValueError(f'Baseline cache failed replay of {case[0]}')
        info['checked'].append(case[0])
    return archive, [info]


def historical(suite):
    """Check each archive in its original strata, then merge focus into historical mid."""
    known = {i:metadata(i, spec) for i, spec in suite}
    archive, sources = {}, []
    for regression, folder, source in ((False, ROOT, 'prior480'),
                                        (True, ROOT/'regression', 'prior1622')):
        report = json.loads((folder/'summary.json').read_text())
        files = [folder/'episodes.csv', folder/'risers.csv', folder/'progress.csv']
        if (report['after_sha256'] != digest(BASELINE) or report['mujoco'] != mj.__version__
                or report['numpy'] != np.__version__):
            raise ValueError('Incompatible archive, rerun with --rerun-baseline')
        info = dict(source=source, sha256={p.name:digest(p) for p in files}, checked=[])
        original = {i:metadata(i, spec) for i, spec in advance.cases(regression)}
        for row in smooth._records(files[0]):
            i = row['case']
            if i in archive or i not in original or known[i]['source'] != source:
                raise ValueError(f'Unexpected archived case {i}')
            archive[i] = (row, [], None)
        for step in smooth._records(files[1]):
            archive[step['case']][1].append(step)
        motion = {}
        for item in smooth._records(files[2]):
            i = item['case']
            if i in motion or any(item.pop(k) != v for k, v in original[i].items()):
                raise ValueError(f'Incorrect archived motion for {i}')
            item.pop('mode')
            motion[i] = item
        if set(motion) != ({PROBE} if regression else set(original)):
            raise ValueError('Incomplete archived motion records')
        for i, old in original.items():
            row, steps, _ = archive[i]
            if [s['step'] for s in steps] != [1, 2, 3, 4]:
                raise ValueError(f'Incomplete archived steps {i}')
            for record in (row, *steps):
                if any(record[k] != v for k, v in old.items()):
                    raise ValueError(f'Archived approach mismatch {i}')
                record.update(source=source, mode='before', split=known[i]['split'])
                if any(record[k] != v for k, v in known[i].items()):
                    raise ValueError(f'Changed physical approach {i}')
        for label, *_ in report['bands']:
            for seed in (41, 42, 43):
                choices = [i for i, m in original.items() if m['split'] == label and m['seed'] == seed]
                i = PROBE if PROBE in choices else choices[0]
                check = measure(BASELINE, known[i], 'before', i in motion)
                if check[:2] != archive[i][:2] or check[2] != motion.get(i):
                    raise ValueError(f'Changed measurements for {i}, use --rerun-baseline')
                if i == PROBE:
                    archive[i] = check
                info['checked'].append(i)
        sources.append(info)
    if set(archive) != set(known):
        raise ValueError('Historical suite differs from the previous release')
    return archive, sources


FRONT = 'front_upward_impulse_ns'
REAR = 'rear_upward_impulse_ns'
TOTAL = 'upward_impulse_ns'
STD = 'speed_std_mps'
SPAN = 'speed_span_mps'
PITCH = 'max_pitch_deg'
MEASURES = ('axle_gap_ns', 'axle_peak_ns', 'riser_peak_ns')
LOWER = (FRONT, REAR, TOTAL, *MEASURES, STD, SPAN, PITCH)
JOINT = dict(speed_both=(STD, SPAN), both_axles=(FRONT, REAR), total_and_gap=(TOTAL, 'axle_gap_ns'))
REPLAY = dict(low=(FRONT, REAR, 'axle_gap_ns', STD, SPAN), mid=(PITCH, STD, SPAN))


def support(row):
    """Across all four risers. A missing crossing cannot earn a smaller impulse."""
    front, rear = row[FRONT], row[REAR]
    if front is None or rear is None:
        return dict.fromkeys(MEASURES)
    peak = max(row[f'{axle}{n}_upward_impulse_ns'] for axle in ('front', 'rear') for n in range(1, 5))
    return dict(axle_gap_ns=abs(front-rear), axle_peak_ns=max(front, rear), riser_peak_ns=peak)


def paired(job):
    i, spec, weights, archived = job
    if archived is None:
        track = spec[0] in {b for b, *_ in BANDS} or i == PROBE
        archived = measure(BASELINE, metadata(i, spec), 'before', track)
    pair, rows, steps, movement = advance.paired((i, spec, weights, archived))
    episodes = []
    for row in rows:
        metrics = support(row)
        episodes.append(dict(row, **metrics))
        pair.update({row['mode']+'_'+k:v for k, v in metrics.items()})
    for k in MEASURES:
        before, after = pair['before_'+k], pair['after_'+k]
        pair['delta_'+k] = None if None in (before, after) else after-before
    return pair, episodes, steps, movement


def improved(pairs):
    eligible = [p for p in pairs if p['both_active_within']]
    fields = {k:(k,) for k in LOWER} | JOINT
    return {k:sum(all(p['delta_'+v] is not None and p['delta_'+v] < 0. for v in keys)
                  for p in eligible) for k, keys in fields.items()}


def summarize(pairs):
    stats = advance.summarize(pairs)
    for mode in ('before', 'after', 'delta'):
        for k in MEASURES:
            stats[mode][k] = distribution([p[mode+'_'+k] for p in pairs])
    stats['improved'] = improved(pairs)
    return stats


def representative(pairs, band):
    """Nearest to both arms' within-band medians, without ranking by improvement."""
    rows = [p for p in pairs if p['split'] == band]
    keys = [mode+'_'+k for mode in ('before', 'after') for k in REPLAY[band]]
    eligible = [p for p in rows if p['both_active_within'] and all(p[k] is not None for k in keys)]
    if not eligible:
        return None
    q = [np.percentile([p[k] for p in rows if p[k] is not None], [25, 50, 75]) for k in keys]
    lo, center, hi = np.array(q).T
    scale = np.maximum(hi-lo, 1.e-8)
    values = np.array([[p[k] for k in keys] for p in eligible])
    scores = (np.abs(values-center)/scale).sum(axis=1)
    r = min(zip(scores, eligible), key=lambda x:(x[0], x[1]['case']))[1]
    return dict(case=r['case'], seed=r['seed'], speed=r['speed'], x=r['start'])


def audit(out, weights, jobs, regression=False, rerun_baseline=False, baseline_cache=None):
    out.mkdir(parents=True, exist_ok=True)
    suite = list(cases(regression))
    hashes = digest(BASELINE), digest(weights)
    archive, sources = {}, []
    if baseline_cache is not None:
        if regression or rerun_baseline:
            raise ValueError('The baseline cache is only for the new approaches')
        archive, sources = cached(baseline_cache, suite)
    elif regression and not rerun_baseline:
        archive, sources = historical(suite)
    pairs, episodes, risers, movement = [], [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = ((i, spec, weights, archive.get(i)) for i, spec in suite)
        for pair, rows, steps, motion in pool.map(paired, tasks):
            pairs.append(pair)
            episodes.extend(rows)
            risers.extend(steps)
            movement.extend(motion)
            if len(pairs)%40 == 0 or len(pairs) == len(suite):
                print(f'{len(pairs)}/{len(suite)} pairs', flush=True)
    if hashes != (digest(BASELINE), digest(weights)):
        raise RuntimeError('Policy changed during the paired evaluation')
    write_csv(out/'pairs.csv', pairs)
    write_csv(out/'episodes.csv', episodes)
    write_csv(out/'risers.csv', risers)
    write_csv(out/'progress.csv', movement)
    with (out/'failures.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(r for r in episodes if not r['active_traverse_within_10pct'])
    bands = smooth.BANDS if regression else BANDS
    stats = dict(scope='regression' if regression else 'fresh', before_sha256=hashes[0],
                 after_sha256=hashes[1], mujoco=mj.__version__, numpy=np.__version__,
                 archived_before=len(archive), archives=sources, bands=bands,
                 holdout_seed=None if regression else SEED, progress_window_ms=advance.WINDOW_MS,
                 progress_delay_ms=advance.DELAY_MS)
    groups = {k:[p for p in pairs if p['split'] == k] for k, *_ in bands}
    groups['all'] = pairs
    if regression:
        groups.update({k:[p for p in pairs if p['source'] == k] for k in ('prior480', 'prior1622')})
        stats['progress3353'] = advance.summarize_progress(movement)
    else:
        demos = {k:representative(pairs, k) for k in REPLAY}
        (out/'cases.json').write_text(json.dumps(demos, indent=2, allow_nan=False)+'\n')
        groups['balanced'] = [p for p in pairs if p['split'] != 'focus']
    for label, group in groups.items():
        s = stats[label] = summarize(group)
        if not regression:
            ids = {p['case'] for p in group}
            s['progress'] = advance.summarize_progress([r for r in movement if r['case'] in ids])
        print(label, len(group), 'pairs', *(f"{k} {s['before'][k]} -> {s['after'][k]}"
              for k in ('active_pass', 'within', 'active_traverse_within_10pct')), flush=True)
    (out/'summary.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--regression', action='store_true')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--rerun-baseline', action='store_true',
                       help='Recompute both controllers even for historical cases')
    modes.add_argument('--baseline-cache', type=Path, help='Use checked fresh baseline measurements')
    modes.add_argument('--prepare-cache', action='store_true',
                       help='Measure just the previous controller for fresh cases into OUT.json')
    args = parser.parse_args()
    if args.prepare_cache:
        if args.regression or args.weights:
            parser.error('--prepare-cache is for the fresh baseline only')
        cache_baseline(args.out, args.jobs)
    elif args.weights is None:
        parser.error('--weights is required for a paired evaluation')
    else:
        audit(args.out, args.weights, args.jobs, args.regression, args.rerun_baseline, args.baseline_cache)
