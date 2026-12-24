"""Paired native trials of Tempo and Stride."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

from . import stride_audit, traction_audit
from .quad_world import COURSES
from .relay_audit import digest
from .relay_audit import speed_changes, summarize
from .tempo_policy import FILE, load

CLOCK = (2.76, 6.26, 8.84, 12.16, 15.8, 20.3, 26.1)


def changes(start=.67, other=.54, times=CLOCK):
    return tuple((t,other if i%2==0 else start) for i,t in enumerate(times))


def run(name, seed=0, speed=.6, *, mode='new', weights=None, callback=None, detail=True, switches=()):
    if mode not in ('old','new'):
        raise ValueError('Unknown controller')
    r = traction_audit.run(name,seed,speed,relay=True,stride=True,tempo=mode=='new',
                           tempo_weights=weights,callback=callback,detail=detail,switches=switches)
    if switches:
        r['switches'] = [list(pair) for pair in switches]
    return r


ARCHIVE = stride_audit.FILE.with_name('audit.json')
FRESH = range(52101,52113)
TEST_CLOCK = (2.44,5.78,9.18,11.72,16.46,20.52,26.86)


def schedules():
    past = dict(stride_audit.schedules())
    yield 'mixed_speed', past['mixed_speed']
    yield 'switches', past['switches']
    yield 'ablation', [('quad_cross',50123,.67,changes()),
                       ('quad_split',48131,.52,speed_changes(.52)),
                       ('quad_split',48131,.68,speed_changes(.68))]
    for name in ('default','speed','regression','repeat','previous'):
        yield name, past[name]
    yield 'last_holdout', past['independent']
    yield 'independent', [(n,k,.60,()) for k in FRESH for n in COURSES]
    yield 'variable', [(n,k,start,changes(start,other,TEST_CLOCK))
                       for k in range(52121,52125) for n in ('quad_cross','quad_split')
                       for start,other in ((.66,.53),(.53,.66))]
    yield 'timing', [(n,k,v,changes(v,other,tuple(t+(shift if i==2 else 0.) for i,t in enumerate(times))))
                     for n,k,v,other,times in [('quad_cross',50123,.67,.54,CLOCK),
                                               ('quad_split',48131,.52,.68,tuple(t for t,_ in speed_changes(.52)))]
                     for shift in (-.24,-.1,.08,.22)]


def checks():
    return dict(**traction_audit.checks(), relay_sha256=digest(stride_audit.relay_audit.FILE),
                stride_sha256=digest(stride_audit.FILE), tempo_sha256=digest(FILE),
                archive_sha256=digest(ARCHIVE))


def trial(pair):
    (n,k,v,switches),arm = pair
    w = load().copy()
    if arm=='no_hold':
        w[6:8] = 0.
    elif arm=='no_balance':
        w[[4,5,8]] = 0.
    elif arm=='no_preview':
        w[:4] = 0.
    return run(n,k,v,switches=switches,mode='old' if arm=='old' else 'new',weights=w)


def evaluate(out,jobs):
    t0 = perf_counter()
    tokens = checks()
    past = json.loads(ARCHIVE.read_bytes())
    if any(tokens[k]!=past[k] for k in ('quad_sha256','traction_sha256','relay_sha256','stride_sha256')):
        raise ValueError('Weight mismatch with Stride')
    archive = {(a['name'],a['seed'],a['speed'],tuple(map(tuple,a.get('switches',())))):a
               for g in past['groups'].values() for c in g['cases'] for a in [c['new']]}
    groups,cache = {},{}
    reused = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for label,cases in schedules():
            arms = ('old','new','no_hold','no_balance','no_preview') if label=='ablation' else ('old','new')
            tasks = []
            for key in cases:
                for arm in arms:
                    if (key,arm) in cache:
                        continue
                    if arm=='old' and key in archive and not key[3] and key[1] not in (0,48108):
                        cache[key,arm] = archive[key]
                        reused += 1
                    else:
                        tasks.append((key,arm))
            for pair,row in zip(tasks,pool.map(trial,tasks),strict=True):
                key,arm = pair
                if arm=='old' and key in archive and row!=archive[key]:
                    raise ValueError(('Stride replay changed',key))
                cache[pair] = row
            rows = [{arm:cache[key,arm] for arm in arms} for key in cases]
            for pair in rows:
                if len({r['layout'] for r in pair.values()})!=1:
                    raise ValueError('Mismatched layouts')
                if not pair['new'].get('switches') and pair['new']!=pair['old']:
                    raise ValueError('Fixed-speed behavior changed')
            names = sorted({c['new']['name'] for c in rows})
            stats = {n:{arm:summarize([c[arm] for c in rows if n=='total' or c[arm]['name']==n])
                        for arm in arms} for n in (*names,'total')}
            groups[label] = dict(stats=stats,cases=rows)
            print(label,[(k,v['passed'],v['stable'],v['early'],v['targets'],v['rear_early'])
                         for k,v in stats['total'].items()],round(perf_counter()-t0,2),flush=True)
    if checks()!=tokens:
        raise ValueError('Weights changed during verification')
    report = dict(**tokens,jobs=jobs,elapsed_s=perf_counter()-t0,physics_hz=500,sample_hz=50,
                  archived_old=reused,stable=past['stable'],slip=past['slip'],groups=groups)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    evaluate(args.out,args.jobs)
