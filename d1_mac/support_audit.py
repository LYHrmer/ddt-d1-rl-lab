"""Paired native trials of Support and Tempo."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

from . import tempo_audit, traction_audit
from .quad_world import COURSES
from .relay_audit import digest, summarize
from .support_policy import FILE, load
from .tempo_audit import changes, TEST_CLOCK

ARCHIVE = tempo_audit.FILE.with_name('audit.json')
FRESH = range(54101,54113)
SHIFT_CLOCK = (2.62,5.90,9.04,11.92,16.2,20.7,26.54)
TARGETS = [('quad_cross',52101,.6,()),('quad_split',52124,.66,changes(.66,.53,TEST_CLOCK))]


def run(name, seed=0, speed=.6, *, mode='new', weights=None, callback=None, detail=True, switches=()):
    if mode not in ('old','new'):
        raise ValueError('Unknown controller')
    r = traction_audit.run(name,seed,speed,relay=True,stride=True,tempo=True,support=mode=='new',
                           support_weights=weights,callback=callback,detail=detail,switches=switches)
    if switches:
        r['switches'] = [list(pair) for pair in switches]
    return r


def historical():
    for label,cases in tempo_audit.schedules():
        if label!='ablation':
            yield label,cases


def schedules():
    yield from historical()
    yield 'fresh', [(name,k,.60,()) for k in FRESH for name in COURSES]
    yield 'shifted', [(name,k,start,changes(start,other,SHIFT_CLOCK))
                      for k in range(54121,54125) for name in ('quad_cross','quad_split')
                      for start,other in ((.65,.54),(.54,.65))]
    yield 'approach', [('quad_cross',52101,v,()) for v in (.56,.575,.585,.595,.605,.615,.625,.64)]
    yield 'ablation', TARGETS


def checks():
    return dict(**tempo_audit.checks(), support_sha256=digest(FILE), tempo_archive_sha256=digest(ARCHIVE))


def trial(pair):
    (name,k,v,s),arm = pair
    w = load().copy()
    if arm=='no_legs':
        w[[0,1,2,3,4,5,8]] = 0.
    elif arm=='no_drive':
        w[[7,9]] = 0.
    elif arm=='no_yaw':
        w[6] = 0.
    return run(name,k,v,mode='old' if arm=='old' else 'new',weights=w,switches=s)


def key(row):
    return row['name'],row['seed'],row['speed'],tuple(map(tuple,row.get('switches',())))


def evaluate(out,jobs):
    start = perf_counter()
    tokens = checks()
    past = json.loads(ARCHIVE.read_bytes())
    if any(tokens[k]!=past[k] for k in ('quad_sha256','traction_sha256','relay_sha256','stride_sha256','tempo_sha256')):
        raise ValueError('Weight mismatch with Tempo')
    prior = {key(c['new']):c['new'] for g in past['groups'].values() for c in g['cases']}
    groups,cache = {},{}
    reused = 0
    def record(label,cases,arms):
        rows = [{arm:cache[case,arm] for arm in arms} for case in cases]
        for case,pair in zip(cases,rows,strict=True):
            if any(key(r)!=case or r['layout']!=pair['old']['layout'] for r in pair.values()):
                raise ValueError(('Mismatched case',case))
            if case in prior and pair['old']!=prior[case]:
                raise ValueError(('Different baseline',case))
        names = sorted({c['new']['name'] for c in rows})
        stats = {n:{arm:summarize([c[arm] for c in rows if n=='total' or c[arm]['name']==n])
                    for arm in arms} for n in (*names,'total')}
        groups[label] = dict(stats=stats,cases=rows)
        print(label,[(k,v['passed'],v['stable'],v['early'],v['targets'],v['rear_early'])
                     for k,v in stats['total'].items()],round(perf_counter()-start,1),flush=True)
        for pair in rows:
            if pair['old']['stable'] and not pair['new']['stable']:
                print('regression',key(pair['new']),pair['new']['terminal'],flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        # Run the two original pairs and mechanism removals first. Reuse
        # identical trials only once in the aggregate groups.
        groups_to_run = dict(schedules())
        order = ['ablation','independent','variable','mixed_speed','switches','timing','speed',
                 'default','regression','repeat','previous','last_holdout','fresh','shifted','approach']
        if set(order)!=set(groups_to_run):
            raise ValueError('Unexpected test set')
        for label in order:
            arms = ('old','new','no_legs','no_drive','no_yaw') if label=='ablation' else ('old','new')
            cases = groups_to_run[label]
            tasks = []
            for case in cases:
                for arm in arms:
                    if (case,arm) in cache:
                        continue
                    if arm=='old' and case in prior and case not in TARGETS:
                        cache[case,arm] = prior[case]
                        reused += 1
                    else:
                        tasks.append((case,arm))
            tasks.sort(key=lambda pair:pair[0][0]!='quad_cross')
            for job,row in zip(tasks,pool.map(trial,tasks),strict=True):
                cache[job] = row
            record(label,cases,arms)
    if checks()!=tokens:
        raise ValueError('Weights changed during verification')
    report = dict(**tokens,jobs=jobs,elapsed_s=perf_counter()-start,physics_hz=500,sample_hz=50,
                  archived_old=reused,stable=past['stable'],slip=past['slip'],groups=groups)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    evaluate(args.out,args.jobs)
