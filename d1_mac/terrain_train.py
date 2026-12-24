"""Train residual actions by paired parameter exploration on unseen approaches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .curriculum_rollout import result, scene, template
from .curriculum_train import draw
from .d435_run import digest
from .efficient_rollout import begin, finish, fork
from .mixed_eval import write_csv
from .terrain_policy import BASELINE, SHAPE, VERSION, Traction, save, validate

SEED = 264254
STD = np.outer([.22,.23,.28,.26,.35,.45,.25],[1.,.85,.7,.78,.60,.45,.45,.5,.5])


def initial():
    # Warm start from timing probes on prior failures. All coefficients,
    # including the biases and the shape of the speed response, remain trainable.
    w = np.zeros(SHAPE)
    w[:,0,0] = [0.,.10,.37]
    w[:,0,1] = [.08,.16,.24]
    w[:,1,0] = [.22,.39,.37]
    w[:,1,1] = [.14,.24,.21]
    w[:,1,3] = [-.16,-.24,-.47]
    w[:,2,0] = [.18,.35,.56]
    w[:,3,0] = [.1,.18,.26]
    w[:,5,0] = [.13,.21,.29]
    return w


def samples(rng,n,dev=False):
    for j in range(n):
        # Independently vary tread depth and rise. The prior course generator
        # varied tread depth only when also varying the heights.
        for k,h in enumerate((.06,.07,.08)):
            v = .45+.35*((j+2*k)%6+rng.random())/6.
            mixed = (j%4==0) if not dev else j%5==1
            group = str(round(h*1000))
            if dev and j>=n-4:
                h += rng.uniform(-.002,.002)
            elif not dev and j%3==1:
                h += rng.uniform(-.004,.006)
            item = draw(rng,group,v,h,mixed=mixed,noise=.65)
            if j%4!=2:
                item['gaps'] = tuple(map(float,rng.uniform(.265,.345,3)))
            yield item
        v = rng.uniform(.45,.8)
        h = rng.uniform(.062,.074)
        item = draw(rng,'uneven',v,h,uneven=.013,mixed=j%2==0,noise=.7)
        item['gaps'] = tuple(map(float,rng.uniform(.265,.345,3)))
        yield item


@lru_cache(maxsize=1)
def source():
    with np.load(BASELINE,allow_pickle=False) as data:
        return dict(data)


def measure(run,m,drive):
    row,steps = finish(run)
    r = result(m,row,steps,drive)
    missing = sum(max(0.,26.-s[k+'_command_air_ms'])/26. for s in steps for k in ('front','rear'))
    support = sum(min(s[k+'_support_ms']/65.,1.) for s in steps for k in ('front','rear'))
    r.update(support=support,term=row['term'],missing=missing)
    r['reward'] += (22*r['hit']+2*support-7*missing-16*row['term']
                    -.6*max(0.,r['peak_pitch']-18.)-8*(row.get('traverse_rmse_mps') or 0.))
    return r


def trial(task):
    m,variants = task
    world,audit,drive = scene(m)
    run = begin(m,audit,template=template,world=world,drive_m=drive)
    head = Traction(dict(source(),traction=variants[0],traction_version=VERSION))
    run.driver.driver.lift.handover = head
    # The first branch is taken before *planning*, not after the swing begins.
    while not run.term and run.p.tick<run.brake+60 and not head.adapting:
        if run.p.tick%48==0:
            snap = fork(run)
        wheel,action,*_ = run.observe()
        run.advance(wheel,action)
    rows = [measure(run,m,drive)]
    if not head.adapting:
        return rows*len(variants)
    for i,w in enumerate(variants[1:],1):
        child = snap if i==len(variants)-1 else fork(snap)
        child.driver.driver.lift.handover.weights = validate(w)
        rows.append(measure(child,m,drive))
    return rows


def collect(pool,specs,variants,labels):
    tasks = sorted(range(len(specs)),key=lambda i:specs[i]['speed']/(2 if specs[i]['kind']=='mixed' else 1))
    records = [None]*len(tasks)
    for i,results in zip(tasks,pool.map(trial,((specs[i],variants[i]) for i in tasks)),strict=True):
        records[i] = [dict(**specs[i],variant=k,**r) for k,r in zip(labels,results,strict=True)]
    return [r for group in records for r in group]


def evaluate(pool,dev,candidates,out,name):
    rows = collect(pool,dev,[list(candidates.values())]*len(dev),list(candidates))
    write_csv(out/(name+'.csv'),rows)
    scores = {}
    for k in candidates:
        scores[k] = {}
        for group in ('60','70','80','uneven'):
            sub = [r for r in rows if r['variant']==k and r['group']==group]
            scores[k][group] = [sum(r[t] for r in sub) for t in ('hit','park','active','steps_active','reward')]
        print(name,k,[s[:2] for s in scores[k].values()],flush=True)
    return scores


def train(out,jobs,updates):
    out.mkdir(exist_ok=False,parents=True)
    start = perf_counter()
    rng = np.random.default_rng(SEED)
    w = initial()
    m,v = np.zeros((2,*SHAPE))
    options = dict(parent=np.zeros_like(w),warm=w.copy())
    logs = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(updates):
            specs = list(samples(rng,5))
            eps = rng.normal(size=(len(specs),*SHAPE))
            for j,s in enumerate(specs):
                if s['group']!='uneven':
                    band = int(s['group'])//10-6
                    eps[j,np.arange(3)!=band] = 0.
            fade = 1.-.64*i/max(1,updates-1)
            rows = collect(pool,specs,[[w+e,w-e] for e in eps*STD*fade],['plus','minus'])
            logs.extend(dict(update=i+1,**r) for r in rows)
            diff = np.array([a['reward']-b['reward'] for a,b in zip(rows[::2],rows[1::2],strict=True)])
            grad = np.mean(eps*np.tanh(diff[:,None,None,None]/22.),axis=0)
            m,v = .72*m+.28*grad,.94*v+.06*grad**2
            w += (.08+.17*fade)*STD*(m/(1.-.72**(i+1)))/(np.sqrt(v/(1.-.94**(i+1)))+1.e-8)
            if (i+1)%5==0 or i+1==updates:
                options[f'step{i+1}'] = w.copy()
                save(out/f'step{i+1}.npz',w)
                write_csv(out/'training.csv',logs)
            print(i+1,'hits',sum(r['hit'] for r in rows),'elapsed',round(perf_counter()-start,1),flush=True)
        fit_s = perf_counter()-start
        dev = list(samples(np.random.default_rng(SEED+1),18,dev=True))
        scores = evaluate(pool,dev,options,out,'development')
        # Compare combined heads on mixed heights as well as pure flights.
        def utility(s):
            hit,park,active,steps,reward = s
            return 4*hit+3*park+active+.12*steps+.004*reward
        keys = [max(options,key=lambda k:utility(scores[k][tag])) for tag in ('60','70','80')]
        combo = np.array([options[k][j] for j,k in enumerate(keys)])
        joint = evaluate(pool,dev,{'combined':combo},out,'combined')
        options['combined'] = combo
        scores.update(joint)
    def objective(k):
        d = scores[k]
        return sum(utility(s) for s in d.values())-4*sum(max(0,scores['parent'][g][1]-s[1]) for g,s in d.items())
    choice = max(options,key=objective)
    save(out/'final.npz',options[choice])
    report = dict(seed=SEED,jobs=jobs,updates=updates,combined=keys,selected=choice,scores=scores,
                  train=len(logs),development=len(dev)*len(options),train_s=fit_s,elapsed_s=perf_counter()-start,
                  before_sha256=digest(BASELINE),after_sha256=digest(out/'final.npz'))
    (out/'fit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('selected',choice,keys,report['elapsed_s'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=6)
    p.add_argument('--updates',type=int,default=20)
    a = p.parse_args()
    train(a.out,a.jobs,a.updates)
