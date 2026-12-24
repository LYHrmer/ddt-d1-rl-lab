"""Search for progress-preserving split-level recoveries in the Pages WASM loop."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from .web_flow import OUT, RANGE, key, scene, schedules, sha, simulate

SEED, CEM = 56123, 6251
STD = np.array([.09,.11,.09,.12,.10,.13,1.8,1.6,2,3.,3.5])
VERSION = 'D1-flow-web-v1'


def policy(pair):
    return dict(version=VERSION,parameters=dict(front=pair[0].tolist(),rear=pair[1].tolist()))


def goals():
    split = {c[:3]:c for label,rows in schedules() if not label.startswith('blind') for c in rows}
    return [split['quad_split',k,v] for k,v in [(56123,.64),(52124,.66),(54122,.65),(54123,.65)]]


def neighbors(cases):
    # Perturb both commanded speeds, preserving the amplitude and timing of each change.
    for n,k,v,s in cases[:2]:
        for dv in (-.002,.002,-.005,.005):
            yield n,k,round(v+dv,4),tuple((t,round(b+dv,4)) for t,b in s)


def reward(r):
    return (2000*r['stable'] + 600*r['passed'] - 1900*r['speed_rmse'] - 2000*r['max_y_m']
            - 17*r['pitch_deg'] - 8*r['yaw_deg'] - 330*r['rollback'] + 160*r['slowest']
            + 19*r['early'] + 17*r['rear_early'] - 100*max(0,r['pitch_deg']-9.5))


def optimize(evaluate):
    cases = goals()
    rng = np.random.default_rng(SEED)
    w = STD*rng.normal(size=(24,2,len(STD)))
    w[:,:,6] += .95
    w[:,:,9] += 2
    w[0] = 0.
    first = evaluate('probe',w,cases[:2])
    # Retest the six best rear interventions on a previously solved split.
    ids = sorted(range(len(w)),key=lambda i:reward(first[i][0]),reverse=True)[:6]
    check = evaluate('rear',w[ids],cases[2:3])
    def score(i):
        r = check[i][0]
        return r['stable'],min(r['early'],8),reward(r)+reward(first[ids[i]][0])
    idx = ids[max(range(len(ids)),key=score)]
    rear = w[idx,1]
    start = max(range(1,len(w)),key=lambda i:reward(first[i][1]))
    mu,sigma = w[start,0],STD*.5
    elite = mu
    rng = np.random.default_rng(CEM)
    finalists = []
    for gen in range(5):
        z = rng.normal(size=(8,len(mu)))
        x = np.vstack([elite,mu,mu+sigma*np.vstack([z,-z])])
        pop = np.array([[v,rear] for v in x])
        results = evaluate('gen'+str(gen),pop,cases[1:2])
        order = sorted(range(len(x)),key=lambda i:reward(results[i][0]),reverse=True)
        top = x[order[:4]]
        elite = top[0]
        mu = .24*mu+.76*top.mean(axis=0)
        sigma = np.maximum(.075*STD,.45*sigma+.55*top.std(axis=0))
        j = next(j for j in order if all(not np.array_equal(pop[j],p) for p in finalists))
        finalists.append(pop[j])
    tests = cases+list(neighbors(cases))
    trials = evaluate('near',np.array(finalists),tests)
    def rank(i):
        rows = trials[i]
        return sum(r['stable'] for r in rows[:4]),sum(r['stable'] for r in rows),sum(map(reward,rows))
    chosen = max(range(len(trials)),key=rank)
    if rank(chosen)[0] != 4:
        raise ValueError('Candidate failed the reference routes')
    return policy(finalists[chosen]),dict(front_start=start,rear=idx,finalist=chosen)


def train(site,out,jobs,verify=False):
    path = out/'recovery-training.json'
    cached = json.loads(path.read_bytes())['batches'] if verify else {}
    env = os.environ.copy()
    env.pop('D1_FLOW_LIMIT',None)
    batches = {}
    with ThreadPoolExecutor(jobs) as pool:
        def evaluate(label,pop,cases):
            options = [policy(w) for w in pop]
            tasks = [(i,c) for c in cases for i in range(len(pop))]
            if verify:
                rows = cached[label]['rows']
            else:
                def rollout(job):
                    i,(n,k,v,s) = job
                    pair, = simulate(site,[scene(n,k)],v,['t'],dict(t=options[i]),env=env,switches=s)
                    return pair['t']
                rows = [[] for _ in options]
                for (i,_),r in zip(tasks,pool.map(rollout,tasks),strict=True):
                    rows[i].append(r)
            if len(rows)!=len(pop):
                raise ValueError(label)
            for group in rows:
                for case,r in zip(cases,group,strict=True):
                    if key(r)!=case or r['layout']!=scene(*case[:2])['layout']:
                        raise ValueError(('Mismatched recovery trial',case))
            batches[label]=dict(options=pop.tolist(),rows=rows)
            print(label,len(tasks),flush=True)
            return rows
        winner,chosen=optimize(evaluate)
    result=dict(seed=SEED,cem=CEM,range_sha256=sha(RANGE),chosen=chosen,
                trials=sum(len(group) for b in batches.values() for group in b['rows']),batches=batches)
    weights=out/'recovery-policy.json'
    if verify:
        if result!=json.loads(path.read_bytes()) or winner['parameters']!=json.loads(weights.read_bytes()):
            raise ValueError('Recovery archive or policy mismatch')
    else:
        out.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
        weights.write_text(json.dumps(winner['parameters'],allow_nan=False,indent=2)+'\n')
    print('chosen',chosen,flush=True)


def combine(out):
    params = json.loads((out/'recovery-policy.json').read_bytes())
    params['progress'] = json.loads((out/'progress-policy.json').read_bytes())
    params['approach'] = json.loads((out/'approach-policy.json').read_bytes())
    spec = dict(version=VERSION,parameters=params)
    (out/'web-policy.json').write_text(json.dumps(spec,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site',type=Path)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--jobs',type=int,choices=range(1,7),default=4)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--verify',action='store_true')
    mode.add_argument('--combine',action='store_true')
    args=parser.parse_args()
    if args.combine:
        combine(args.out)
    else:
        train(args.site,args.out,args.jobs,args.verify)
