"""Paired Stride and frozen Relay trials with matching control clocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

from . import relay_audit, traction_audit
from .quad_world import COURSES
from .relay_audit import digest
from .stride_policy import FILE, load
from .relay_audit import speed_changes, summarize


def run(name, seed=0, speed=.6, *, mode='new', weights=None, callback=None, detail=True, switches=()):
    if mode not in ('new', 'old'):
        raise ValueError('Unknown controller')
    r = traction_audit.run(name, seed, speed, relay=True, stride=mode=='new',
                           stride_weights=weights, callback=callback, detail=detail, switches=switches)
    if switches:
        r['switches'] = [list(pair) for pair in switches]
    return r


ARCHIVE = relay_audit.FILE.with_name('audit.json')
FRESH = range(50101, 50113)


def schedules():
    past = dict(relay_audit.schedules())
    yield 'switches', past['switches']
    yield 'ablation', [k for k in past['switches'] if k[0]=='quad_split']
    yield 'default', past['default']
    yield 'speed', past['speed']
    yield 'regression', past['regression']
    yield 'repeat', past['repeat']
    yield 'previous', past['independent']
    yield 'independent', [(n, seed, .6, ()) for seed in FRESH for n in COURSES]
    # New geometry paired with unseen change times and amplitudes.
    yield 'mixed_speed', [(n, seed, start, tuple((t, other if i%2==0 else start)
                            for i, t in enumerate((2.76, 6.26, 8.84, 12.16, 15.8, 20.3, 26.1))))
                          for n in ('quad_split','quad_cross') for seed in range(50121,50125)
                          for start, other in ((.67,.54),(.54,.67))]


def trial(task):
    (n, k, v, switches), arm = task
    w = load().copy()
    if arm == 'no_front':
        w[[0,2]] = 0.
    if arm == 'no_transfer':
        w[[4,5]] = 0.
    return run(n, k, v, switches=switches, mode='old' if arm=='old' else 'new', weights=w)


def checks():
    return dict(**traction_audit.checks(), relay_sha256=digest(relay_audit.FILE),
                stride_sha256=digest(FILE), archive_sha256=digest(ARCHIVE))


def evaluate(out, jobs):
    t0 = perf_counter()
    tokens = checks()
    past = json.loads(ARCHIVE.read_text())
    for key in ('quad_sha256', 'traction_sha256', 'relay_sha256'):
        if tokens[key] != past[key]:
            raise ValueError('Different archive weights')
    archive = {(a['name'],a['seed'],a['speed'],tuple(map(tuple,a.get('switches',())))):a
               for g in past['groups'].values() for c in g['cases'] for a in [c['new']]}
    groups, cache = {}, {}
    reused = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for label, cases in schedules():
            arms = ('old','new','no_front','no_transfer') if label=='ablation' else ('old','new')
            tasks = []
            for key in cases:
                for arm in arms:
                    if (key, arm) in cache:
                        continue
                    if arm=='old' and key in archive and not key[3] and key[1] not in (0,48108):
                        cache[key, arm] = archive[key]
                        reused += 1
                    else:
                        tasks.append((key, arm))
            for pair, row in zip(tasks, pool.map(trial, tasks), strict=True):
                key, arm = pair
                if arm=='old' and key in archive and row!=archive[key]:
                    raise ValueError(('Changed reference trajectory', key))
                cache[pair] = row
            rows = [{arm:cache[key,arm] for arm in arms} for key in cases]
            for pair in rows:
                if len({row['layout'] for row in pair.values()})!=1:
                    raise ValueError('Unmatched terrain')
                if 'switches' not in pair['new'] and pair['old']!=pair['new']:
                    raise ValueError('Fixed-speed trajectory changed')
            names = sorted({pair['new']['name'] for pair in rows})
            stats = {n:{arm:summarize([c[arm] for c in rows if n=='total' or c[arm]['name']==n])
                        for arm in arms} for n in (*names,'total')}
            groups[label] = dict(stats=stats, cases=rows)
            print(label, [(k, s['passed'], s['stable'], s['early'], s['targets'], s['rear_early'])
                          for k, s in stats['total'].items()], round(perf_counter()-t0,2), flush=True)
    if checks()!=tokens:
        raise ValueError('Weights changed during evaluation')
    data = dict(**tokens, jobs=jobs, elapsed_s=perf_counter()-t0, physics_hz=500, sample_hz=50,
                archived_old=reused, stable=past['stable'], slip=past['slip'], groups=groups)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--jobs', type=int, choices=range(1,9), default=5)
    args = p.parse_args()
    evaluate(args.out, args.jobs)
