"""Train on difficult transfers and compare stance feedback with held-out approaches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .atec_courses import SEQUENCE
from .curriculum_balance import Balance, LOW, HIGH, SIZE, save
from .curriculum_policy import VERSION, BASELINE
from .curriculum_rollout import scene, template, result
from .curriculum_train import draw
from .d435_run import digest
from .efficient_rollout import begin, fork, finish
from .mixed_eval import write_csv

SEED = 263840
SCALE = np.r_[[.64,.67,.54],np.repeat([.19,.20,.25,.25,.26],6),
              [.035,.07,.04,.035]*2,[.046,.09,.05,.045]]


def warm():
    w = np.zeros(SIZE)
    w[:LOW] = [.15,.63,.05]
    # Symmetric leg displacement and wheel feedforward from a downhill probe.
    w[HIGH:] = [.23,0.,0.,0.]*2+[.36,.25,0.,0.]
    return w


@lru_cache(maxsize=2)
def base(path):
    with np.load(path,allow_pickle=False) as data:
        return data['curriculum']


def measure(run,m,drive):
    row,steps = finish(run)
    r = result(m,row,steps,drive)
    # Progress toward physical landings, retained support and honest failures.
    # The policy observes no ground-truth positions, contacts or test labels.
    target = (6.30 if m['kind']=='mixed' else 2.) if steps else 1.50
    dx = float(np.clip(row['x_end']-target,0.,sum(m['gaps'])+.6 if steps else 5.))
    support = sum(min(s[k+'_support_ms']/70.,1.) for s in steps for k in ('front','rear'))
    deficit = sum(max(0.,20.-s[k+'_command_air_ms'])/20. for s in steps for k in ('front','rear'))
    r.update(dx=dx,support=support,term=row['term'],loss=deficit)
    r['reward'] += 12.*dx+2.*support-5.*deficit-18.*row['term']
    return r


def trial(task):
    path,m,variants = task
    world,audit,drive = scene(m)
    run = begin(m,audit,template=template,world=world,drive_m=drive)
    head = run.driver.driver.lift.handover = Balance(base(path),VERSION,variants[0])
    snap = None
    while not run.term and run.p.tick<run.brake+60 and not head.changed:
        if run.p.tick%55==0:
            snap = fork(run)
        wheel,action,*_ = run.observe()
        run.advance(wheel,action)
    rows = [measure(run,m,drive)]
    if not head.changed:
        return rows*len(variants)
    for i,w in enumerate(variants[1:],1):
        child = snap if i==len(variants)-1 else fork(snap)
        child.driver.driver.lift.handover.set_balance(w)
        rows.append(measure(child,m,drive))
    return rows


def batch(rng,i):
    for j in range(12):
        v = .45+.35*((i*5+j)%12+rng.random())/12.
        if j<3:
            yield draw(rng,'medium',v,.060,mixed=j==2,noise=.5)
        elif j==3:
            yield draw(rng,'variable',v,.068,uneven=.012,mixed=True,noise=.5)
        else:
            h = .080 if j<9 else rng.uniform(.075,.091)
            yield draw(rng,'high',v,h,uneven=.002 if j==9 else 0.,mixed=j==11,noise=.35)
    for j,tile in enumerate((6+i%2,7-i%2,2+i%4,10+i%4)):
        yield draw(rng,SEQUENCE[tile],rng.uniform(.46,.77),level=(.65,.86,.98,1.12)[(i+j)%4],
                   tile=tile if tile>=6 else None,noise=.2)


def validation(rng):
    for tag,h,n in [('medium',.060,12),('mid',.070,8),('high',.080,20),('variable',.070,8)]:
        for j in range(n):
            yield draw(rng,tag,.45+.35*(j+rng.random())/n,h,uneven=.013 if tag=='variable' else 0.,
                       mixed=tag=='variable' or j%5==0,noise=.5)
    for tile in (2,6,7,10,11,12,13):
        for level in (.69,1.):
            yield draw(rng,SEQUENCE[tile],rng.uniform(.49,.74),tile=tile,level=level,noise=.3)


def collect(pool,path,specs,ws,labels):
    order = sorted(range(len(specs)),key=lambda i:(specs[i]['kind']=='stairs',specs[i]['speed']))
    tasks = [(path,specs[j],ws[j]) for j in order]
    data = [None]*len(tasks)
    for j,rs in zip(order,pool.map(trial,tasks),strict=True):
        data[j] = [dict(**specs[j],variant=k,**r) for k,r in zip(labels,rs,strict=True)]
    return [r for rs in data for r in rs]


def train(out,source,jobs=8,updates=16):
    out.mkdir(parents=True,exist_ok=False)
    source_sha = digest(source)
    t = perf_counter()
    rng = np.random.default_rng(SEED)
    w = warm()
    m,v = np.zeros((2,SIZE))
    logs = []
    options = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(updates):
            specs = list(batch(rng,i))
            eps = rng.normal(size=(len(specs),SIZE))
            eps[:12,HIGH:] = 0.
            eps[12:,:HIGH] = 0.
            eps[:3,LOW:] = 0.
            eps[4:12,:LOW] = 0.
            fade = 1.-.68*i/max(1,updates-1)
            rows = collect(pool,source,specs,[[w+e,w-e] for e in eps*SCALE*fade],['plus','minus'])
            logs.extend(dict(update=i+1,**r) for r in rows)
            diff = np.array([a['reward']-b['reward'] for a,b in zip(rows[::2],rows[1::2],strict=True)])
            gradient = np.mean(eps*np.tanh(diff[:,None]/14.),axis=0)
            m = .65*m+.35*gradient
            v = .94*v+.06*gradient**2
            w = w+(.10+.16*fade)*SCALE*(m/(1.-.65**(i+1)))/(np.sqrt(v/(1.-.94**(i+1)))+1.e-8)
            if (i+1)%4==0 or i+1==updates:
                label = f'step-{i+1:02}'
                options[label] = w.copy()
                save(out/(label+'.npz'),source,w)
                write_csv(out/'training.csv',logs)
                print(label,'elapsed',round(perf_counter()-t,2),'high hits',
                      sum(r['hit'] for r in logs[-128:] if r['group']=='high'),flush=True)
        fit_s = perf_counter()-t
        dev = list(validation(np.random.default_rng(SEED+1)))
        records = collect(pool,source,dev,[list(options.values())]*len(dev),list(options))
        write_csv(out/'development.csv',records)
    scores = {}
    for key in options:
        group = [r for r in records if r['variant']==key]
        scores[key] = {}
        for tag in ('medium','high','road'):
            rows = [r for r in group if (r['group'] in SEQUENCE if tag=='road' else
                    r['group']==tag or (tag=='high' and r['group'] in ('mid','variable')))]
            scores[key][tag] = [sum(r['hit'] for r in rows),sum(r['active'] or 0 for r in rows),
                                sum(r['reward'] for r in rows)/len(rows)]
    keys = [max(options,key=lambda k:scores[k][tag]) for tag in ('medium','high','road')]
    w = np.r_[options[keys[0]][:LOW],options[keys[1]][LOW:HIGH],options[keys[2]][HIGH:]]
    if digest(source)!=source_sha:
        raise ValueError('Input checkpoint changed')
    save(out/'final.npz',source,w)
    report = dict(seed=SEED,jobs=jobs,updates=updates,selected=keys,scores=scores,
                  train=len(logs),development=len(records),train_s=fit_s,elapsed_s=perf_counter()-t,
                  before_sha256=digest(BASELINE),parent_sha256=source_sha,after_sha256=digest(out/'final.npz'))
    (out/'fit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('selected',keys,report['elapsed_s'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=8)
    args = p.parse_args()
    train(args.out,args.source,args.jobs)
