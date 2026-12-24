"""Train the browser Range residual in the same MuJoCo WASM loop as the demo.

The 62 previously published changing-speed routes are development data. Only
web_range evaluates the independent 56xxx routes. --verify replays selection
from the archived fitness rows, without running physics or modifying weights.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from .web_range import SUPPORT, OUT, sha, key, scene, schedules, simulate

PROBE_SEED, CEM_SEED = 33019, 5147
# The first phase searches without limiting activation by the magnitude of a
# command change. Tempo activity is in [0,1], so both ramp factors are one.
OPEN = (-.1, -.1, 1.1)
WINDOWS = ((.70,.30,.50),(.70,.28,.65),(.70,.20,.85),(.70,.32,.62),(.70,.24,.54))
REPAIRS = ((.70,.28,.65),(.70,.32,.62),(.70,.30,.65),(.70,.31,.50),
           (.70,.31,.55),(.70,.27,.50),(.72,.30,.50),(.75,.30,.50),
           (.64,.30,.50),(.80,.30,.50),(.60,.30,.50),(.65,.28,.65))


def weight(w, window=OPEN):
    rear, front, rough = w.tolist()
    mem, start, limit = window
    return dict(version='D1-range-web-v1',parameters=dict(
        rear=rear,front=front,rough=rough,mem=mem,start=start,limit=limit))


def score(r):
    return (2000*r['stable'] + 600*r['passed'] + 80*r['early'] + 105*r['rear_early']
            - 60*r['pitch_deg'] - 18*r['yaw_deg'] - 300*r['max_y_m'] - 1000*r['speed_rmse'])


def select(measure):
    plan = dict(schedules())
    groups = ('switches','mixed_speed','variable','timing','shifted')
    cases = [c for group in groups for c in plan[group]]
    hard = [next(c for c in cases if c[:3]==marker) for marker in (
        ('quad_split',54122,.65),('quad_split',54123,.65),
        ('quad_split',52124,.66),('quad_cross',54123,.54))]
    other = [c for c in cases if c not in hard]
    # Axle knee intercepts and slopes, hip pairs, drive, load transfer, yaw damping.
    std = np.array([.075,.11,.08,.12,.08,.085,1.6,1.6,1.45])
    mean = np.array([[-.015,-.06,.035,.025,0.,.015,.8,.4,.6],
                     [.008,.015,-.005,.015,.015,0.,.15,-.25,.4],
                     [.02,.04,0.,0.,0.,-.01,.45,-.10,.5]])
    dev = std*np.array([[1.0],[.75],[.75]])
    probe = mean + dev*np.random.default_rng(PROBE_SEED).normal(size=(16,*mean.shape))
    probe[0] = mean
    rows = measure('probe',{i:weight(w) for i,w in enumerate(probe)},hard)
    rear = max(rows,key=lambda i:sum(map(score,rows[i][:2])))
    rough = max(rows,key=lambda i:(rows[i][3]['stable'],rows[i][3]['early']))
    # Start with the lowest-pitch finishes that stayed inside the yaw limit.
    ends = [i for i,rr in rows.items() if rr[2]['passed'] and rr[2]['yaw_deg']<14]
    seeds = sorted(ends,key=lambda i:rows[i][2]['pitch_deg'])[:3]
    if not seeds:
        raise RuntimeError('No viable initial pitch responses')
    center = probe[seeds,1].mean(axis=0)
    sigma = dev[1]*.85
    elite = np.zeros(9)
    rng = np.random.default_rng(CEM_SEED)
    for gen in range(4):
        pop = np.repeat(probe[[rear]],14,axis=0)
        pop[:,2] = probe[rough,2]
        noise = rng.normal(size=(6,len(std)))
        pop[:,1] = np.vstack([elite,center,center+sigma*np.vstack((noise,-noise))])
        rows = measure('cem'+str(gen),{i:weight(w) for i,w in enumerate(pop)},hard[2:3])
        ranked = np.argsort([score(rows[i][0]) for i in range(len(pop))])
        best = pop[ranked[-3:],1,:]
        center = .2*center+.8*best.mean(axis=0)
        sigma = np.maximum(.12*std,.6*sigma+.4*best.std(axis=0))
        elite = best[-1]
    w = pop[ranked[-1]]
    # Mine regressions. Re-test both split cases and the pitch case when
    # tuning the activation windows. The rough-terrain branch stays fixed.
    rows = measure('check',{0:weight(w)},hard+other)[0]
    bad = [c for c,r in zip(hard+other,rows,strict=True) if not r['stable']]
    opts = {i:weight(w,u) for i,u in enumerate(WINDOWS)}
    gates = measure('gate',opts,hard[:3]+bad)
    feasible = [i for i,rr in gates.items() if all(r['stable'] for r in rr)]
    if not feasible:
        raise RuntimeError('No candidate recovered all hard cases')
    first = max(feasible,key=lambda i:sum(map(score,gates[i])))
    order = hard+bad+[c for c in other if c not in bad]
    rows = measure('first',{0:opts[first]},order)[0]
    critical = [c for c,r in zip(order,rows,strict=True) if not r['stable']]
    winner = first
    if critical:
        repair = measure('repair',{i:weight(w,u) for i,u in enumerate(REPAIRS)},critical)
        fixed = {REPAIRS[i] for i,rr in repair.items() if all(r['stable'] for r in rr)}
        eligible = [i for i in feasible if WINDOWS[i] in fixed]
        if not eligible:
            raise RuntimeError('No recovery window retained the previous hard cases')
        winner = max(eligible,key=lambda i:sum(map(score,gates[i])))
    return opts[winner],dict(rear=rear,rough=rough,front_seeds=seeds,
                             pitch=int(ranked[-1]),first=first,gate=winner)


def train(site,out,jobs,cache=None,verify=False):
    batches = {}
    with ThreadPoolExecutor(jobs) as pool:
        def measure(label,opts,cases):
            if any(c[1]>=56101 for c in cases):
                raise RuntimeError('Holdout used during selection')
            table = {str(i):w for i,w in opts.items()}
            trials = {}
            if cache is not None:
                saved = cache[label]
                if table != saved['options']:
                    raise RuntimeError(('Unmatched CEM options',label))
                trials = saved['result']
            else:
                def run(task):
                    name,(n,k,v,s) = task
                    return simulate(site,[scene(n,k)],v,[name],{name:table[name]},switches=s)[0][name]
                trials = {name:[] for name in table}
                tasks = [(name,c) for name in table for c in cases]
                for (name,_),r in zip(tasks,pool.map(run,tasks),strict=True):
                    trials[name].append(r)
            if trials.keys()!=table.keys():
                raise ValueError(('Unmatched candidate indices',label))
            layouts = [scene(n,k)['layout'] for n,k,_,_ in cases]
            for rr in trials.values():
                for row,trial,layout in zip(rr,cases,layouts,strict=True):
                    if key(row)!=trial or row['layout']!=layout:
                        raise ValueError(('Wrong route or timing',label,trial))
            batches[label] = dict(options=table,result=trials)
            print(label,len(opts)*len(cases),flush=True)
            return {int(name):rr for name,rr in trials.items()}
        winner,chosen = select(measure)
    policy = (json.dumps(winner,indent=2,allow_nan=False)+'\n').encode()
    report = dict(support_sha256=sha(SUPPORT),range_sha256=hashlib.sha256(policy).hexdigest(),
                  probe_seed=PROBE_SEED,seed=CEM_SEED,columns=40,physics_hz=500,sample_hz=50,depth_hz=10,
                  trials=sum(len(rows) for b in batches.values() for rows in b['result'].values()),
                  chosen=chosen,batches=batches)
    if verify:
        if policy!=(out/'web-policy.json').read_bytes() or report!=json.loads((out/'web-training.json').read_bytes()):
            raise RuntimeError('The weights or reconstructed CEM selections differ')
    else:
        out.mkdir(exist_ok=True,parents=True)
        (out/'web-policy.json').write_bytes(policy)
        (out/'web-training.json').write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')
    print('Selected',chosen,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('site',type=Path)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--jobs',type=int,default=4,choices=range(1,7))
    p.add_argument('--verify',action='store_true')
    a = p.parse_args()
    cache = json.loads((a.out/'web-training.json').read_bytes())['batches'] if a.verify else None
    train(a.site,a.out,a.jobs,cache=cache,verify=a.verify)
