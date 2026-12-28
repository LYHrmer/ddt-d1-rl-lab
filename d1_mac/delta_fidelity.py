"""Rebuild selected copied training labels from rest on a fresh simulator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from .delta_samples import NEUTRAL, branch, road
from .delta_cases import FOCUS, save, prior_signatures, read_base
from .delta_probe import prefix


def tasks(work):
    data=json.loads((work/'rollouts-hard.json').read_text())
    if data['weights']!=prior_signatures() or not data.get('tracks_reindexed'):
        raise ValueError('Stale training data')
    by_name={c['name']:c for c in read_base(work,'hard')}
    seen=set()
    for r in data['rows']:
        name=r['name']
        if name in FOCUS:
            arms=[0,2]   # unchanged plus a continuous request at every decision
        elif name not in seen:
            arms=[0]     # also check each other episode's first sampled state
        else:
            continue
        seen.add(name)
        for a in arms:
            yield by_name[name],r,a


def reproduce(job):
    c,r,a=job
    label=r['branches'][a]
    act=tuple(label['action'])
    if (a==0)!=(act==NEUTRAL):
        raise ValueError('Mismatched action')
    s=prefix(c,r['index'])
    x,t=branch(s,c,r['tick'],act,road(c['domain']))
    ref=dict(label,action=act)
    if list(x)!=r['obs'] or t!=ref:
        keys=[k for k in ref if ref[k]!=t[k]]
        raise ValueError((c['name'],r['index'],a,keys))
    return [c['name'],r['index'],a,t['state'],t['active'],t['total_edge']]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows=[]
        for r in pool.map(reproduce,tasks(args.work)):
            rows.append(r)
            if len(rows)%16==0:
                print('exact',len(rows),flush=True)
    save(args.work/'verified.json',rows)
    print('verified',len(rows),flush=True)
