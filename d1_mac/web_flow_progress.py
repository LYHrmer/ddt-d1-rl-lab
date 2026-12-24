"""Fit when to help a rear swing using history, speed loss and heading."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from .web_flow import OUT, BASE, key, schedules, scene, sha, simulate
from .web_flow_train import VERSION, goals, neighbors, reward

# Historical trial indices mined from a first recovery pass, before any
# 58xxx layout or blind speed is evaluated. These never enter the controller.
STRESS = dict(switches=[1,3,5],mixed_speed=[3],variable=[2,4,7,8,12,13,15],
              timing=[0,4,5,6,7],shifted=[3,7,11,15],generalize=[7,8,15])
# Relative speed deficit, recent transfer magnitude, command-history threshold.
OPTIONS = [[.45,0,.18],[.45,.05,.18],[.45,.1,.18],[.45,.2,.18],[.45,.28,.18],[.45,.05,.14],
           [.45,.05,.40],[.45,.05,.30],[.45,0,.52]]
SUBSET = [0,1,13,14,21,25,29,15,16,17,18,19,4,8,26]


def cases():
    base = goals()
    stress = [group[i] for name,group in schedules() for i in STRESS.get(name,())]
    grid = base+stress+list(neighbors(base))
    return [grid[i] for i in SUBSET]


def rank(rows):
    return (sum(r['stable'] for r in rows[:2]),sum(r['stable'] for r in rows),
            sum(r['rear_early'] for r in rows),sum(r['early'] for r in rows),
            sum(map(reward,rows)))


def fit(site,out,jobs,verify=False):
    dest = out/'progress-training.json'
    recovery = out/'recovery-policy.json'
    policy = json.loads(recovery.read_bytes())
    specs = cases()
    if verify:
        rows = json.loads(dest.read_bytes())['rows']
    else:
        env = os.environ.copy()
        env.pop('D1_FLOW_LIMIT',None)
        def trial(task):
            i,(n,k,v,s) = task
            p = dict(version=VERSION,parameters=dict(**policy,progress=OPTIONS[i]))
            pair, = simulate(site,[scene(n,k)],v,['t'],dict(t=p),switches=s,env=env)
            return pair['t']
        work = [(i,c) for c in specs for i in range(len(OPTIONS))]
        rows = [[] for opt in OPTIONS]
        with ThreadPoolExecutor(jobs) as pool:
            for (i,_),r in zip(work,pool.map(trial,work),strict=True):
                rows[i].append(r)
    if len(rows)!=len(OPTIONS):
        raise ValueError('Incorrect recovery grid')
    scores = []
    for i,group in enumerate(rows):
        for case,r in zip(specs,group,strict=True):
            if key(r)!=case or scene(*case[:2])['layout']!=r['layout']:
                raise ValueError(('Different trial or layout',case))
        scores.append(list(rank(group)))
        print(i,scores[-1],flush=True)
    winner = max(range(len(rows)),key=scores.__getitem__)
    data = dict(recovery_sha256=sha(recovery),archive_sha256=sha(BASE),options=OPTIONS,
                trials=len(rows)*len(specs),rows=rows,scores=scores,chosen=winner)
    path = out/'progress-policy.json'
    if verify:
        if data!=json.loads(dest.read_bytes()) or OPTIONS[winner]!=json.loads(path.read_bytes()):
            raise ValueError('Changed progress fit')
    else:
        path.write_text(json.dumps(OPTIONS[winner])+'\n')
        dest.write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')
    print('chosen',winner)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site',type=Path)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--jobs',type=int,choices=range(1,7),default=4)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    fit(args.site,args.out,args.jobs,args.verify)
