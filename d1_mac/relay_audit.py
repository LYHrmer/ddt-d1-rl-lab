"""Paired trials of the frozen Traction controller and learned Relay."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
from time import perf_counter

from . import traction_audit
from .quad_world import COURSES
from .relay_policy import FILE,load

ROOT=Path(__file__).parent/'results'
ARCHIVE=ROOT/'traction/audit.json'
FRESH=tuple(range(48101,48113))


def run(name,seed=0,speed=.6,*,mode='new',weights=None,callback=None,detail=True,switches=()):
    if mode not in ('new','old','no_contact'):
        raise ValueError('Unknown policy')
    def sample(s):
        if not s.relay:
            s.quad.assist=[0.,0.]
        if callback:
            callback(s)
    r=traction_audit.run(name,seed,speed,mode='no_contact' if mode=='no_contact' else 'new',
                              relay=mode!='old',relay_weights=weights,callback=sample,detail=detail,switches=switches)
    if switches:
        r['switches']=[list(pair) for pair in switches]
    return r


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def trial(task):
    (n,k,v,switches),mode=task
    if mode=='no_transfer':
        w=load().copy()
        w[10]=0.
        return run(n,k,v,weights=w,switches=switches)
    return run(n,k,v,mode=mode,switches=switches)


def speed_changes(start):
    other={.52:.68,.68:.52}[start]
    return tuple((t,other if i%2==0 else start) for i,t in enumerate((3.,6.,9.,12.,16.,21.,27.)))


def schedules():
    def fixed(indices):
        return [(name,k,.60,()) for k in indices for name in COURSES]
    yield 'default',fixed([0])
    yield 'speed',[(name,k,v,()) for k in range(43201,43205) for v in (.52,.68) for name in COURSES]
    yield 'regression',fixed(range(44101,44113))
    yield 'repeat',fixed(range(46101,46113))
    yield 'independent',fixed(FRESH)
    # Alternate at fixed times, even if policies arrive at different obstacles.
    yield 'switches',[(name,k,v,speed_changes(v)) for k in (43202,48130,48131)
                      for name in ('quad_split','quad_cross') for v in (.52,.68)]
    yield 'ablation',[('quad_cross',43202,.68,()),('quad_cross',43202,.52,()),
                      ('quad_split',43202,.52,()),('quad_cross',44112,.60,()),
                      ('quad_split',44111,.60,()),('quad_split',46103,.60,())]


def summarize(rows):
    r=traction_audit.summarize(rows)
    rear=[e for row in rows for e in row['events'] if e['leg']>=2]
    r.update(rear_early=sum(e['early'] for e in rear),rear_targets=len(rear))
    return r


def evaluate(out,jobs):
    start=perf_counter()
    fingerprints=dict(**traction_audit.checks(),relay_sha256=digest(FILE),archive_sha256=digest(ARCHIVE))
    past=json.loads(ARCHIVE.read_text())
    if any(past[k]!=v for k,v in traction_audit.checks().items()):
        raise ValueError('Stale Traction baseline')
    archive={(a['name'],a['seed'],a['speed'],()):a for g in past['groups'].values()
             for c in g['cases'] for a in [c['new']]}
    groups={}
    cache={}
    reused=0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for label,cases in schedules():
            arms=('old','new','no_contact','no_transfer') if label=='ablation' else ('old','new')
            tasks=[]
            for key in cases:
                for arm in arms:
                    if (key,arm) in cache:
                        continue
                    # Replay defaults and all #43202 cases even when an archive exists.
                    if arm=='old' and key in archive and key[1] not in (0,43202,44112):
                        cache[key,arm]=archive[key]
                        reused+=1
                    else:
                        tasks.append((key,arm))
            for task,row in zip(tasks,pool.map(trial,tasks),strict=True):
                key,arm=task
                if arm=='old' and key in archive and row!=archive[key]:
                    raise ValueError(('Old trace changed',key))
                cache[task]=row
            rows=[{arm:cache[key,arm] for arm in arms} for key in cases]
            for pair in rows:
                if len({r['layout'] for r in pair.values()})!=1:
                    raise ValueError('Mismatched layouts')
            stats={n:{arm:summarize([row[arm] for row in rows if n=='total' or row[arm]['name']==n])
                      for arm in arms} for n in (*COURSES,'total') if n=='total' or any(k[0]==n for k in cases)}
            groups[label]=dict(stats=stats,cases=rows)
            print(label,[(k,v['passed'],v['stable'],v['early'],v['targets'])
                         for k,v in stats['total'].items()],round(perf_counter()-start,2),flush=True)
    if fingerprints!=dict(**traction_audit.checks(),relay_sha256=digest(FILE),archive_sha256=digest(ARCHIVE)):
        raise ValueError('Policy changed')
    data=dict(**fingerprints,jobs=jobs,elapsed_s=perf_counter()-start,physics_hz=500,sample_hz=50,
              archived_old=reused,stable=past['stable'],slip=past['slip'],groups=groups)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    evaluate(args.out,args.jobs)
