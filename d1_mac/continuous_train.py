"""Antithetic return optimization for an irregular transfer and a taller ascent."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .continuous_policy import BASELINE, BASIC, SIZE, save
from .continuous_rollout import group, TargetAudit, measure
from .d435_run import digest
from .hard_audit import holdout, geometry, local
from .mixed_eval import write_csv

SEED = 262301
SIGMA = np.r_[np.array([.19,.16,.20,.20,.27,.18,.3,.25,.3,.25]),
              np.full(10,.18),np.full(5,.45),.60,.52,.42,.45,
              np.tile([.28,.25,.24,.2,.32,.28,.32,.28],6)]


def initial():
    # Warm-start from the actuator direction of the preceding release and
    # a uniform first-lift timing probe. No initial speed preference.
    w = np.zeros(SIZE)
    with np.load(BASELINE,allow_pickle=False) as f:
        w[:10] = .55*f['handover']
    w[BASIC:].reshape(-1,8)[:-1,:4] = [.42,.12,.12,.10]
    return w


@lru_cache(maxsize=1)
def anchors():
    return [next(r for r in group if r['case']==case and r['suite']==suite)
            for group,case,suite in [(geometry(),6758,'terrain'),(local(),6698,'combined'),
              (holdout.cases('terrain'),6570,'terrain'),(holdout.cases('combined'),6570,'combined')]]


def spec(tag,mode,seed,v,x,noise,sensor,layout=None,mixed=False,grade=0.):
    return dict(group=tag,scenario=mode,seed=seed,speed=float(v),start=float(x),noise_seed=noise,
                sensor_seed=sensor,layout=layout,mixed=mixed,grade=grade)


def approach(m,tag='anchor',dv=0.,dx=0.,sensor=None):
    return spec(tag,m['scenario'],m['seed'],m['speed']+dv,m['start']+dx,m['noise_seed'],
                m['sensor_seed'] if sensor is None else sensor)


def climb(rng,j,i):
    h = (.06,.065,.070,.060,.070,.080,.060,.065)[j]
    rough = j in (1,4,7)
    mixed = j in (6,7)
    rises = (h,)*4
    depths = (.30,)*3
    if rough:
        rises = tuple(map(float,h+rng.uniform(-.004,.004,4)))
        depths = tuple(map(float,rng.uniform(.285,.33,3)))
    v = .45+.35*((j+i)%8+rng.random())/8
    seed = int(rng.integers(10**7,2*10**8))
    return spec('mixed' if mixed else 'high','sensor' if (j+2*i)%5==0 else 'clean',
                41+(i+j)%3,v,rng.uniform(-.22,.22),seed,seed,(rises,depths),mixed,
                float(rng.uniform(3.,7.)) if mixed else 0.)


def batch(rng,i):
    a = anchors()
    for j in range(3):
        yield approach(a[j if j<2 else 2+i%2])
    for j in range(2):
        yield approach(a[(i+j)%4],'close',rng.uniform(-.012,.012),rng.uniform(-.024,.024),
                       int(rng.integers(10**7,2*10**8)) if j else None)
    for j in range(3):
        m = a[(j+i)%4]
        v = .45+.35*((j+i)%3+rng.random())/3
        yield approach(m,'range',v-m['speed'],rng.uniform(-.22,.22))
    for j in range(8):
        yield climb(rng,j,i)


def dev():
    rng = np.random.default_rng(SEED+1)
    for m in anchors():
        yield approach(m)
        for j in range(5):
            yield approach(m,'close',rng.uniform(-.009,.009),rng.uniform(-.018,.018),
                           int(rng.integers(10**7,2*10**8)) if j%2 else None)
        for j in range(6):
            v = .45+.35*(j+rng.random())/6
            yield approach(m,'range',v-m['speed'],rng.uniform(-.21,.21))
    for j in range(8):
        seed = SEED*1000+j
        yield spec('guard','clean' if j<6 else 'sensor',41+j%3,
                   rng.uniform(.75,.80) if j%2 else rng.uniform(.45,.75),
                   rng.uniform(-.25,.25),seed,seed)
    for i in range(3):
        for j in range(8):
            yield climb(rng,j,i)


def score(meta,row,steps):
    r = measure(row,steps,meta['speed'])
    progress = sum(np.clip((r[k] or 0.)/(180.*meta['speed']),0.,1.) for k in ('dx2','third_dx_mm'))
    air = sum(min(1.,s[a+'_command_air_ms']/40.) for s in steps for a in ('front','rear'))
    r.update(command_air=air,risers=sum(s['crossed'] for s in steps),
             actions=sum(s['active'] for s in steps))
    # Retain dense shaping even on a parked run that missed one active lift.
    error = min(20.,abs(r['bias'])) if r['bias'] is not None else 20.
    reward = (14.*r['park']+14.*r['active']+13.*r['hit']+7.*r['risers']+6.*r['actions']
              +3.*air+6.*progress-1.4*error-.25*max(0.,r['pitch']-14.)
              -.06*sum(min(70.,max(0.,-r[k])) for k in ('jx3','jx4'))
              +.10*np.clip(r['reward'],-110.,60.))
    r['return_value'] = float(reward)
    return r


def rollout(task):
    meta,weights = task
    outcomes,ticks = group(meta,weights,TargetAudit)
    if meta['layout'] is None:
        from .robust_env import geometry
        rises,gaps = geometry(meta['scenario'],meta['noise_seed'])
    else:
        rises,gaps = meta['layout']
    x = 6.30 if meta['mixed'] else 2.
    for _,steps in outcomes:
        for k,step in enumerate(steps):
            if abs(step['edge_m']-x-sum(gaps[:k]))>1.e-8 or abs(step['rise_mm']-rises[k]*1000.)>1.e-6:
                raise ValueError('Training layout disagrees with physical risers')
    return [score(meta,*rs) for rs in outcomes],ticks


def collect(pool,cases,weights,labels):
    order = sorted(range(len(cases)),key=lambda j:cases[j]['speed']/(1.88 if cases[j]['mixed'] else 1.))
    tasks = [(cases[j],weights[j]) for j in order]
    result = [None]*len(tasks)
    saved = 0
    for j,(rs,n) in zip(order,pool.map(rollout,tasks),strict=True):
        result[j] = [dict(**cases[j],variant=k,shared_ticks=n,**r) for k,r in zip(labels,rs,strict=True)]
        saved += n*(len(rs)-1)
    return result,saved


def ranking(rows):
    def misses(tag):
        return sum(not r['hit'] for r in rows if r['group']==tag)
    return [misses('guard'),misses('anchor'),
            sum(not r['hit'] or abs(r['bias'])>5. for r in rows if r['group']=='anchor'),
            misses('range')+misses('close'),sum(not r['hit'] or abs(r['bias'])>5. for r in rows),
            -float(np.mean([r['return_value'] for r in rows]))]


def high_rank(rows):
    return [sum(not r['hit'] for r in rows),sum(not r['active'] for r in rows),
            -float(np.mean([r['return_value'] for r in rows]))]


def train(out,jobs=8,updates=16):
    if min(jobs,updates)<1:
        raise ValueError('Positive jobs and updates required')
    out.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    rng = np.random.default_rng(SEED)
    base = initial()
    checks = {'initial':base}
    logs = []
    saved = 0
    x,m,v = np.zeros((3,SIZE))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(updates):
            specs = list(batch(rng,i))
            eps = rng.standard_normal((len(specs),SIZE))
            eps[:8,BASIC:] = 0.
            eps[8:,:BASIC] = 0.
            f = 1.-i/max(1,updates-1)
            probes = [[base+SIGMA*(x+sign*(.26+.74*f)*e) for sign in (1,-1)] for e in eps]
            pairs,ticks = collect(pool,specs,probes,['plus','minus'])
            saved += ticks
            logs.extend(dict(update=i+1,**r) for pair in pairs for r in pair)
            diff = np.array([a['return_value']-b['return_value'] for a,b in pairs])
            g = (np.tanh(diff/12.)[:,None]*eps).mean(axis=0)
            m,v = .65*m+.35*g,.94*v+.06*g*g
            x = np.clip(.99*x+(.08+.19*f)*(m/(1.-.65**(i+1)))/
                        (np.sqrt(v/(1.-.94**(i+1)))+1.e-8),-3.,3.)
            if (i+1)%4==0 or i+1==updates:
                label = f'step-{i+1:02}'
                checks[label] = base+SIGMA*x
                save(out/(label+'.npz'),checks[label])
                write_csv(out/'training.csv',logs)
                print(label,round(perf_counter()-start,2),'s',sum(r['hit'] for r in logs[-128:]),flush=True)
        training = perf_counter()-start
        cases = list(dev())
        results,ticks = collect(pool,cases,[list(checks.values())]*len(cases),list(checks))
        rows = [r for group in results for r in group]
        write_csv(out/'development.csv',rows)
        regular = {k:ranking([r for r in rows if r['variant']==k and not r['layout']]) for k in checks}
        high = {k:high_rank([r for r in rows if r['variant']==k and r['layout']]) for k in checks}
        rk,hk = min(regular,key=regular.get),min(high,key=high.get)
        final = np.r_[checks[rk][:BASIC],checks[hk][BASIC:]]
        save(out/'final.npz',final)
    fit = perf_counter()-start
    info = dict(seed=SEED,dev_seed=SEED+1,updates=updates,jobs=jobs,parameters=SIZE,
                training_n=len(logs),dev_n=len(rows),training_s=training,selection_s=fit-training,
                fit_s=fit,training_saved_ticks=saved,dev_saved_ticks=ticks,regular=regular,high=high,
                selected=[rk,hk],weights=final.tolist(),sha256=digest(out/'final.npz'),
                before_sha256=digest(BASELINE))
    (out/'fit.json').write_text(json.dumps(info,allow_nan=False,indent=2)+'\n')
    print(regular,high,info['selected'],fit,flush=True)
    return info


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    train(args.out,args.jobs)
