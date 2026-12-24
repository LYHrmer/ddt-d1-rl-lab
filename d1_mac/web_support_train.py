"""Fit an 85 ms support forecast with browser-WASM CEM and paired command trials."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np

from .web_support import OUT, TEMPO, scene, simulate, schedules, sha, key

PROBE_SEED, CEM_SEED = 190, 27191
KEYS = 'start left bent hind load hipF hipR drive transfer yaw front threshold'.split()
MEAN = np.array([.104,-.04,.08,.05,.0,0.,0.,.8,-.6,1.,0.,0.])
STD = np.array([.008,.088,.07,.10,.07,.07,.06,1.4,.9,1.5,0,0])


def weight(x):
    values = dict(zip(KEYS, x[:len(KEYS)].tolist(), strict=True))
    values['brace'] = float(x[len(KEYS)]) if len(x)>len(KEYS) else 0.
    return dict(version='D1-support-web-v1', parameters=values)


def score(rows):
    return sum(1800*r['stable'] + 120*r['passed'] + 60*r['early'] + 80*r['rear_early']
               - 12*r['pitch_deg'] - 15*r['yaw_deg'] - 950*r['max_y_m'] - 1200*r['speed_rmse']
               for r in rows)


def select(measure):
    plan = dict(schedules())
    cross = next(t for t in plan['independent'] if t[:2] == ('quad_cross',52101))
    split = next(t for t in plan['variable'] if t[:3] == ('quad_split',52124,.66))
    hard = [cross,split]
    probes = np.vstack([MEAN,MEAN+STD*np.random.default_rng(PROBE_SEED).normal(size=(17,len(KEYS)))])
    attempt = measure('probe',dict(enumerate(probes)),hard)
    anchor = max(attempt,key=lambda i:(sum(r['stable'] for r in attempt[i]),score(attempt[i])))
    center,sigma = MEAN.copy(),STD.copy()
    center[0],sigma[0] = .122,.011
    rng = np.random.default_rng(CEM_SEED)
    pop = center + sigma*rng.normal(size=(12,len(KEYS)))
    pop[0],pop[1] = probes[anchor],probes[anchor]
    pop[1,0] = .113
    finalists = {}
    for g in range(4):
        opts = dict(enumerate(pop,start=g*12))
        results = measure('cem'+str(g),opts,hard)
        # Keep joint successes that only trigger at a substantial projected pitch.
        for i,w in opts.items():
            if w[0]>=.102 and all(r['stable'] for r in results[i]):
                finalists[i] = w
        ranked = sorted(opts,key=lambda i:score(results[i]),reverse=True)
        elite = np.array([opts[i] for i in ranked[:4]])
        center = .2*center+.8*elite.mean(axis=0)
        sigma = .6*sigma+.4*elite.std(axis=0)
        center[0] = max(.118,center[0])
        pop = center+sigma*rng.normal(size=pop.shape)
        pop[:,0] = np.clip(pop[:,0],.102,.145)
    if not finalists:
        raise RuntimeError('No support policy passed both hard cases')
    record = {i:[] for i in finalists}
    for group in ('switches','mixed_speed','variable','timing'):
        rows = measure(group,finalists,plan[group])
        for i in finalists:
            record[i].extend(rows[i])
    winner = max(finalists,key=lambda i:(sum(r['stable'] for r in record[i]),score(record[i])))
    # Fit a short-rise lookahead for changing pace. The first batch probes
    # two directions and a regression where broader, unfiltered preview failed.
    options = {}
    gains = ((.024,.04),(.024,.046),(.024,.05),(.024,.055),(.032,.05),(.032,.055),(.035,.06),(.024,.06))
    for i,setting in enumerate(gains):
        w = finalists[winner].copy()
        w[-2:] = setting
        options[i] = w
    courses = [t for t in plan['mixed_speed'] if t[0]=='quad_cross']
    varied = [t for t in plan['variable'] if t[0]=='quad_cross']
    batches = ([courses[4],courses[5],varied[2]],courses[:4]+courses[6:],
               varied[:2]+varied[3:]+plan['timing'][:4])
    history = {i:[] for i in options}
    for j,(cases,keep) in enumerate(zip(batches,(3,2,1),strict=True)):
        rows = measure('preview'+str(j),options,cases)
        for i,rr in rows.items():
            history[i].extend(rr)
        def rank(i):
            rr = history[i]
            return (sum(r['stable'] for r in rr),sum(r['early']+3*r['rear_early'] for r in rr),
                    sum(r['rear_early'] for r in rr),i)
        feasible = [i for i in options if all(r['stable'] for r in history[i])]
        options = {i:options[i] for i in sorted(feasible,key=rank,reverse=True)[:keep]}
        if not options:
            raise RuntimeError('No short-rise candidate passed every regression')
    preview,w = next(iter(options.items()))
    # Check differential hip action under a growing heading error. The
    # actuator bound and the front-axle load gate stay fixed in all trials.
    options = {i:np.append(w,z) for i,z in enumerate((-.05,.05,-.12,.12,-.20,.20))}
    result = measure('brace',options,[('quad_cross',52112,.6,())])
    best = max(options,key=lambda i:(result[i][0]['stable'],score(result[i])))
    return options[best],dict(probe=anchor,recovery=winner,preview=preview,brace=best)


def train(site,out,jobs,cache=None,verify=False):
    batches = {}
    with ThreadPoolExecutor(jobs) as pool:
        def measure(label,opts,cases):
            table = {str(i):weight(w) for i,w in opts.items()}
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
    policy = (json.dumps(weight(winner),indent=2,allow_nan=False)+'\n').encode()
    report = dict(tempo_sha256=sha(TEMPO),support_sha256=hashlib.sha256(policy).hexdigest(),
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
