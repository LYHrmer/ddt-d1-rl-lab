"""Frozen smooth versus advance, with a separate mid-speed stress sample."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import pace_audit as pace, split_audit as split, smooth_audit as smooth
from .clear_audit import distribution
from .d435_run import digest
from .mixed_eval import write_csv
from .pace_run import run_episode
from .timing_eval import DELAY_MS

ROOT = Path(__file__).parent/'results/smooth'
BASELINE = ROOT/'smooth.npz'
SEED = 251306
BANDS = (*smooth.BANDS, ('focus', .575, .615))
PROBE = 3353
WINDOW_MS = 180
DISTANCES = ('rear2_dx180_mm', 'rear2_wheel_dx180_mm')
FIELDS = tuple(k for module in (pace, split, smooth) for k in (*module.FLAGS, *module.MEASURES))


def cases(regression=False):
    """Use fresh IDs, one permutation of distance bins per P1 and speed range."""
    if regression:
        for older, source in ((False, 'prior360'), (True, 'prior1262')):
            for i, spec in smooth.cases(older):
                yield i, (source, *spec[1:])
        return
    rng = np.random.default_rng(SEED)
    i, n = 4534, 40
    for label, lo, hi in BANDS:
        for seed in (41, 42, 43):
            speeds = lo+(hi-lo)*(np.arange(n)+rng.random(n))/n
            starts = .35-.70*(rng.permutation(n)+rng.random(n))/n
            for v, x in zip(speeds, starts):
                yield i, (label, float(v), 0., seed, float(x))
                i += 1


def metadata(i, spec):
    meta = smooth.metadata(i, spec)
    if meta['source'] == 'focus':
        meta['split'] = 'focus'
    return meta


class ProgressAudit(split.SupportAudit):
    """Capture positions at control boundaries from the physics audit, before integration."""
    def __init__(self, *args):
        super().__init__(*args)
        self.positions = {}

    def record(self, p, action):
        # xpos and geom_xpos are the poses at the start of this 2 ms step.
        ms = 2*self.count
        if ms % DELAY_MS == 0:
            wheel = p.d.geom_xpos
            self.positions[ms] = (float(p.d.xpos[p.b, 0]),
                                  .5*float(wheel[p.w[2], 0]+wheel[p.w[3], 0]))
        super().record(p, action)

    def metrics(self, p, term):
        return dict(super().metrics(p, term), positions=self.positions)


def progress(positions, second):
    issue = second['rear_flex_ms']
    start = issue + DELAY_MS if issue is not None else None
    end = start + WINDOW_MS if start is not None else None
    a, b = positions.get(start), positions.get(end)
    row = dict(rear2_flex_ms=issue, start_ms=start, end_ms=end,
               rear2_edge_ms=second['rear_edge_ms'], rear2_active=second['rear_active'])
    for j, k in enumerate(DISTANCES):
        row[k] = 1000.*(b[j]-a[j]) if a and b else None
    return row


def measure(path, meta, mode, track=True):
    if not track:
        return (*smooth.measure(path, meta, mode), None)
    row, steps, _ = run_episode(path, meta['seed'], meta['speed'], meta['start'],
                                audit_type=ProgressAudit)
    motion = progress(row.pop('positions'), steps[1])
    row.update(meta, mode=mode)
    smooth.annotate(row, steps)
    return row, [dict(**meta, mode=mode, **s) for s in steps], motion


def _before(case):
    return measure(BASELINE, metadata(*case), 'before')


def fingerprint():
    return dict(seed=SEED, before_sha256=digest(BASELINE), mujoco=mj.__version__,
                numpy=np.__version__, window_ms=WINDOW_MS, delay_ms=DELAY_MS)


def cache_baseline(path, jobs):
    """Optional overlap with training. Keep these measurements separate from selection."""
    config = fingerprint()
    suite = list(cases())
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = []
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
    """Re-run 18 stratified cases, including the previous failure, before reuse."""
    known = {i:metadata(i, spec) for i, spec in suite}
    archive, sources = {}, []
    for folder, source in ((ROOT, 'prior360'), (ROOT/'regression', 'prior1262')):
        report = json.loads((folder/'summary.json').read_text())
        files = [folder/'episodes.csv', folder/'risers.csv']
        if (report['after_sha256'] != digest(BASELINE) or report['mujoco'] != mj.__version__
                or report['numpy'] != np.__version__):
            raise ValueError('Incompatible archived baseline, rerun with --rerun-baseline')
        info = dict(source=source, sha256={p.name:digest(p) for p in files}, checked=[])
        ids = []
        for row in smooth._records(files[0]):
            i = row['case']
            if i in archive or i not in known or source != known[i]['source']:
                raise ValueError(f'Unexpected archived case {i}')
            archive[i] = (row, [], None)
            ids.append(i)
        for step in smooth._records(files[1]):
            archive[step['case']][1].append(step)
        for i in ids:
            row, steps, _ = archive[i]
            if [s['step'] for s in steps] != [1, 2, 3, 4]:
                raise ValueError(f'Incomplete archived steps {i}')
            for record in (row, *steps):
                record.update(source=source, mode='before')
                if any(record[k] != v for k, v in known[i].items()):
                    raise ValueError(f'Archived approach mismatch {i}')
        for label, *_ in smooth.BANDS:
            for seed in (41, 42, 43):
                choices = [i for i in ids if known[i]['split'] == label and known[i]['seed'] == seed]
                i = PROBE if PROBE in choices else choices[0]
                check = measure(BASELINE, known[i], 'before', i == PROBE)
                if check[:2] != archive[i][:2]:
                    raise ValueError(f'Archived measurements changed for {i}, use --rerun-baseline')
                archive[i] = check
                info['checked'].append(i)
        sources.append(info)
    if set(archive) != set(known):
        raise ValueError('Historical suite does not match the released baseline')
    return archive, sources


def paired(job):
    i, spec, weights, archived = job
    meta = metadata(i, spec)
    track = meta['source'] in {b for b, *_ in BANDS} or i == PROBE
    before = archived or measure(BASELINE, meta, 'before', track)
    after = measure(weights, meta, 'after', track)
    pair, movement = meta.copy(), []
    for row, _, motion in (before, after):
        pair.update({row['mode']+'_'+k:row[k] for k in FIELDS})
        if track:
            movement.append(dict(**meta, mode=row['mode'], **motion))
    smooth.differences(pair)
    return pair, [before[0], after[0]], before[1]+after[1], movement


def summarize(pairs):
    stats = smooth.summarize(pairs)
    for mode in ('before', 'after'):
        s = stats[mode]
        s['rear2_crossed'] = s['rear2_edge_mm']['valid']
        s['rear23_clear'] = sum(p[mode+'_rear23_free'] and p[mode+'_rear23_positive_edge']
                                for p in pairs)
    for axle in ('rear', 'rear23'):
        k = 'delta_'+axle+'_upward_impulse_ns'
        stats['both_active_within_lower_'+axle+'_upward'] = sum(
            p['both_active_within'] and p[k] is not None and p[k] < 0. for p in pairs)
    return stats


def summarize_progress(rows):
    """Only compare the same fixed 180 ms window. Retain blanks for missing onsets."""
    stats = {}
    for mode in ('before', 'after'):
        stats[mode] = {k:distribution([r[k] for r in rows if r['mode'] == mode]) for k in DISTANCES}
    return stats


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
                 holdout_seed=None if regression else SEED, progress_window_ms=WINDOW_MS,
                 progress_delay_ms=DELAY_MS)
    groups = {k:[p for p in pairs if p['split'] == k] for k, *_ in bands}
    groups['all'] = pairs
    if regression:
        groups.update({k:[p for p in pairs if p['source'] == k] for k in ('prior360', 'prior1262')})
        stats['progress3353'] = summarize_progress(movement)
    else:
        groups['balanced'] = [p for p in pairs if p['split'] != 'focus']
    for label, group in groups.items():
        s = stats[label] = summarize(group)
        if not regression:
            ids = {p['case'] for p in group}
            s['progress'] = summarize_progress([r for r in movement if r['case'] in ids])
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
