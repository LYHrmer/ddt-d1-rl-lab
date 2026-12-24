"""Paired native trials of Range and Support."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

from . import support_audit, traction_audit
from .quad_world import COURSES
from .relay_audit import digest, summarize
from .range_policy import FILE, load
from .tempo_audit import changes, TEST_CLOCK

ARCHIVE = support_audit.FILE.with_name('audit.json')
FRESH = range(56101,56113)
TEST_TIMES = (2.56,5.74,9.12,11.70,16.04,20.76,26.84)
TARGETS = [('quad_cross',52101,v,()) for v in (.58,.62)]


def run(name, seed=0, speed=.6, *, mode='new', weights=None, callback=None, detail=True, switches=()):
    if mode not in ('old','new'):
        raise ValueError('Unknown controller')
    r = traction_audit.run(name,seed,speed,relay=True,stride=True,tempo=True,support=True,use_range=mode=='new',
                           range_weights=weights,callback=callback,detail=detail,switches=switches)
    if switches:
        r['switches'] = [list(pair) for pair in switches]
    return r



SPEED_ARCHIVE = ARCHIVE.with_name('approach.json')
OFFSET = tuple(i/10000 for i in range(5625,6400,50))
SPEEDS = tuple(i/1000 for i in range(560,641,5))


def historical():
    for label,cases in support_audit.schedules():
        if label not in ('ablation','approach'):
            yield label,cases
    yield 'approach', [('quad_cross',52101,v,()) for v in SPEEDS]


def schedules():
    yield from historical()
    yield 'offset', [('quad_cross',52101,v,()) for v in OFFSET]
    yield 'novel', [(name,k,.6,()) for k in FRESH for name in COURSES]
    yield 'generalize', [(n,k,v,changes(v,b,TEST_TIMES))
                         for k in range(56121,56125) for n in ('quad_cross','quad_split')
                         for v,b in ((.64,.55),(.55,.64))]
    yield 'ablation', TARGETS


def checks():
    return dict(**support_audit.checks(),range_sha256=digest(FILE),support_archive_sha256=digest(ARCHIVE),
                approach_sha256=digest(SPEED_ARCHIVE))


def baseline():
    data = json.loads(ARCHIVE.read_bytes())
    if any(data[k]!=v for k,v in support_audit.checks().items()):
        raise ValueError('Changed Support baseline')
    prev = {support_audit.key(c['new']):c['new'] for g in data['groups'].values() for c in g['cases']}
    for pair in json.loads(SPEED_ARCHIVE.read_bytes())['mac']:
        row = pair['new']
        if prev.setdefault(support_audit.key(row),row)!=row:
            raise ValueError('Changed speed sweep')
    return prev


class Active(Exception):
    pass


def inactive_trial(case):
    # Stop at the very first nonzero correction. Until then no coefficient
    # of the new actor has been used, so the full trajectory is reusable.
    def track(session):
        if session.quad.recovery>0:
            raise Active
    name,k,v,s=case
    try:
        return run(name,k,v,switches=s,callback=track,weights=[0.]*10)
    except Active:
        return None


def screen(out,jobs):
    start=perf_counter()
    prior=baseline()
    cases=list(dict.fromkeys(c for _,group in historical() for c in group))
    cases.sort(key=lambda c:(c[0] not in ('quad_cross','quad_rocks'), -prior[c]['pitch_deg']))
    active,quiet=[],[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i,(case,row) in enumerate(zip(cases,pool.map(inactive_trial,cases),strict=True)):
            if row is None:
                active.append(case)
                print('active',i,*case[:3],flush=True)
            else:
                if row!=prior[case]:
                    raise ValueError(('Baseline mismatch',case))
                quiet.append(case)
            if i%30==0:
                print('tested',i+1,len(active),round(perf_counter()-start),flush=True)
    data=dict(quiet=quiet,active=active,elapsed_s=perf_counter()-start,
              archive=digest(ARCHIVE),sweep=digest(SPEED_ARCHIVE),
              source=digest(Path(__file__).with_name('range_policy.py')))
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
    return data


def unpack(case):
    name,k,v,sw = case
    return name,k,v,tuple(map(tuple,sw))


def verify_screen(data):
    quiet = set(map(unpack,data['quiet']))
    active = set(map(unpack,data['active']))
    expected = {c for _,rows in historical() for c in rows}
    if (quiet & active or quiet|active!=expected or data['archive']!=digest(ARCHIVE) or
            data['sweep']!=digest(SPEED_ARCHIVE) or
            data['source']!=digest(Path(__file__).with_name('range_policy.py'))):
        raise ValueError('Mismatched historical screening data')
    return quiet


def trial(pair):
    (name,k,v,sw),arm=pair
    w=load().copy()
    if arm=='no_legs':
        w[:7]=0.
    if arm=='no_drive':
        w[7:9]=0.
    if arm=='no_yaw':
        w[9]=0.
    return run(name,k,v,switches=sw,mode='old' if arm=='old' else 'new',weights=w)


def evaluate(out,jobs,screen_file=None):
    start=perf_counter()
    tokens=checks()
    past=json.loads(ARCHIVE.read_bytes())
    prior=baseline()
    info=json.loads(screen_file.read_bytes()) if screen_file else None
    quiet=verify_screen(info) if info else set()
    groups,cache={},{}
    reused=0
    plan=dict(schedules())
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for label in ['ablation','approach',*[n for n in plan if n not in ('ablation','approach')]]:
            arms=('old','new','no_legs','no_drive','no_yaw') if label=='ablation' else ('old','new')
            cases=plan[label]
            tasks=[]
            for case in cases:
                for arm in arms:
                    if (case,arm) in cache:
                        continue
                    if arm=='old' and case in prior and case not in TARGETS:
                        cache[case,arm]=prior[case]
                        reused+=1
                    elif arm=='new' and case in quiet:
                        cache[case,arm]=prior[case]
                    else:
                        tasks.append((case,arm))
            tasks.sort(key=lambda job:job[0][0]!='quad_cross')
            for job,row in zip(tasks,pool.map(trial,tasks),strict=True):
                cache[job]=row
            rows=[{a:cache[c,a] for a in arms} for c in cases]
            for c,pair in zip(cases,rows,strict=True):
                if any(support_audit.key(r)!=c or r['layout']!=pair['old']['layout'] for r in pair.values()):
                    raise ValueError(('Mismatched trials',c))
                if c in prior and pair['old']!=prior[c]:
                    raise ValueError(('Different baseline',c))
                if pair['old']['stable'] and not pair['new']['stable']:
                    print('regression',label,c,flush=True)
            names=sorted({c['new']['name'] for c in rows})
            stats={n:{a:summarize([p[a] for p in rows if n=='total' or p[a]['name']==n]) for a in arms}
                   for n in (*names,'total')}
            groups[label]=dict(stats=stats,cases=rows)
            print(label,[(k,v['passed'],v['stable'],v['early'],v['targets'],v['rear_early'])
                         for k,v in stats['total'].items()],round(perf_counter()-start,1),flush=True)
    if checks()!=tokens:
        raise ValueError('Weights changed during verification')
    report=dict(**tokens,jobs=jobs,elapsed_s=perf_counter()-start,physics_hz=500,sample_hz=50,
                archived_old=reused,screened_inactive=len(quiet),screen_seconds=info['elapsed_s'] if info else 0.,
                stable=past['stable'],slip=past['slip'],groups=groups)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    p.add_argument('--prepare',action='store_true',help='Measure activation on the previous suite only')
    p.add_argument('--screen',type=Path,help='Use a screen produced with this source and these archives')
    args=p.parse_args()
    if args.prepare:
        screen(args.out,args.jobs)
    else:
        evaluate(args.out,args.jobs,args.screen)
