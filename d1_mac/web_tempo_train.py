"""Train the browser command-history residual in the exact MuJoCo WASM loop."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from .web_tempo import OUT, STRIDE, simulate, scene, sha, speed_changes, cross_changes

SEED = 51048131
KEYS = ('front','rear','lowFront','lowRear','load','frontAccel','rearAccel','transfer','push','hipFront','hipRear')
STD = np.array([.010,.012,.022,.018,.012,.014,.009,.55,.72,.038,.042])
LOW = np.array([-.025,-.045,-.045,-.05,-.04,-.055,-.04,-1.5,-1.2,-.14,-.14])
HIGH = np.array([.065,.065,.14,.12,.04,.055,.055,1.5,2.,.14,.14])


def weight(w):
    return dict(version='D1-tempo-web-v1',parameters=dict(zip(KEYS,map(float,w),strict=True),trail=.065,fold=.16,hip=0.))


def reward(rows):
    values = [1200*r['passed'] + 520*r['stable'] + 250*r['lifted']/r['targets']
              + (440*r['rear_early']+260*r['early'])/r['targets']
              - 500*r['speed_rmse'] - 8*r['pitch_deg'] - 5*r['yaw_deg']
              - 130*r['max_y_m'] - 800*r['smooth'] for r in rows]
    return float(.75*np.mean(values)+.25*min(values))


def shifted(v, offset):
    return [(round(t+offset,2),w) for t,w in speed_changes(v)]


def select(measure):
    rng = np.random.default_rng(SEED)
    pop = np.array([[lead,0.,low,.01,0.,0.,0.,.4,1.,-.04,0.]
                    for lead in (0.,.02,.04) for low in (0.,.03,.06,.09)])
    def batch(pop):
        return {str(i):weight(x) for i,x in enumerate(pop)}
    anchor = [('split',48131)]
    gen = batch(pop)
    slow = measure('slow',gen,anchor,.52,speed_changes(.52))
    fast = measure('fast',gen,anchor,.68,speed_changes(.68))
    def sorted_by_return(keys,batches):
        def rank(k):
            rr = [r for rows in batches for r in rows[k]]
            return (sum(x['stable'] for x in rr),reward(rr))
        return sorted(keys,key=rank,reverse=True)
    order = sorted_by_return(gen,[slow,fast])
    center = pop[list(map(int,order[:3]))].mean(axis=0)
    sigma = STD
    elite = [pop[int(order[0])]]
    for i, (offset, direction) in enumerate(((-.22,.52),(.16,.52),(-.12,.68))):
        noise = rng.normal(size=(4,len(center)))
        pop = np.clip(np.vstack([center,elite[-1],center+sigma*np.vstack([noise,-noise])]),LOW,HIGH)
        gen = batch(pop)
        trials = [measure(f'low{i}',gen,anchor,.52,speed_changes(.52)),
                  measure(f'high{i}',gen,anchor,.68,speed_changes(.68)),
                  measure(f'jitter{i}',gen,anchor,direction,shifted(direction,offset))]
        order = sorted_by_return(gen,trials)
        best = pop[list(map(int,order[:3]))]
        center = .2*center+.8*best.mean(axis=0)
        sigma = np.maximum(.20*STD,.55*sigma+.45*best.std(axis=0))
        elite.extend(best[1::-1])
    finalists = {}
    for w in elite:
        if weight(w) not in finalists.values():
            finalists[str(len(finalists))] = weight(w)
    checks = [measure('paired_low',finalists,anchor+[('split',43202),('split',48130)],.52,speed_changes(.52)),
              measure('paired_high',finalists,anchor+[('split',43202),('split',48130)],.68,speed_changes(.68))]
    standard = {k:v for k,v in finalists.items() if all(r['stable'] for b in checks for r in b[k])}
    if not standard:
        raise RuntimeError('No candidate clears all six reference schedules')
    harder = [measure('early',standard,anchor,.52,shifted(.52,-.18)),
              measure('late',standard,anchor,.52,shifted(.52,.24)),
              measure('brake',standard,anchor,.68,shifted(.68,.10)),
              measure('cross',standard,[('cross',50123)],.67,cross_changes(.67))]
    def rank(k):
        fixed = [r for b in checks for r in b[k]]
        extra = [r for b in harder for r in b[k]]
        return (int(harder[-1][k][0]['stable']),sum(r['stable'] for r in extra),
                sum(r['rear_early'] for r in fixed),sum(r['early'] for r in fixed),
                sum(r['lifted'] for r in fixed+extra),reward(fixed+extra))
    winner = max(standard,key=rank)
    return standard[winner],dict(member=winner,ranking={k:rank(k) for k in standard})


def train(site,out,jobs,cache=None,verify=False):
    batches={}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        def measure(label,options,layouts,v=.6,switches=()):
            routes=[scene('quad_'+k,i) for k,i in layouts]
            if cache is None:
                names=list(options)
                def run(keys):
                    return simulate(site,routes,v,keys,{k:options[k] for k in keys},switches=switches)
                arms=pool.map(run,[names[i::jobs] for i in range(min(jobs,len(names)))])
                result={k:[] for k in names}
                for sub in arms:
                    for row in sub:
                        for k,r in row.items():
                            result[k].append(r)
            else:
                if cache[label]['options']!=options:
                    raise ValueError(('Candidate mismatch',label))
                result=cache[label]['result']
            for k in options:
                for row,route in zip(result[k],routes,strict=True):
                    if (row['seed'],row['name'],row['layout'],row['speed'],row.get('switches',[]))!=(
                         route['seed'],route['id'],route['layout'],v,[list(p) for p in switches]):
                        raise ValueError(('Wrong trial',label,k))
            batches[label]=dict(options=options,result=result)
            print(label,len(options)*len(routes),flush=True)
            return result
        weights,chosen=select(measure)
    encoded=(json.dumps(weights,indent=2,allow_nan=False)+'\n').encode()
    count=sum(len(rows) for b in batches.values() for rows in b['result'].values())
    report=dict(stride_sha256=sha(STRIDE),tempo_sha256=hashlib.sha256(encoded).hexdigest(),
                seed=SEED,columns=40,physics_hz=500,sample_hz=50,depth_hz=10,
                trials=count,chosen=chosen,batches=batches)
    record=json.dumps(report,allow_nan=False,separators=(',',':'))+'\n'
    if verify:
        if encoded!=(out/'web-policy.json').read_bytes() or json.loads(record)!=json.loads((out/'web-training.json').read_bytes()):
            raise ValueError('Stored Tempo and reconstructed weights or selections differ')
    else:
        out.mkdir(exist_ok=True,parents=True)
        (out/'web-policy.json').write_bytes(encoded)
        (out/'web-training.json').write_text(record)
    print('Selected',chosen,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('site',type=Path)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--jobs',type=int,choices=range(1,5),default=4)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    cache=json.loads((a.out/'web-training.json').read_bytes())['batches'] if a.verify else None
    train(a.site,a.out,a.jobs,cache=cache,verify=a.verify)
