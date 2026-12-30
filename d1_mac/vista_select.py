"""Tune the fixed controller and Vista on the same development courses."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from copy import deepcopy
import numpy as np
import os,sys
from .vista_course import courses
from .vista_data import read,save,ROOT
from .vista_train import episode

# Same motor options for fixed and learned decision layers. The historical
# tuned rules also run unchanged, alongside this new geometry-aware rule.
RULES=[[.60,.138,.185,0.],[.75,.133,.176,.022],[.92,.142,.194,.043]]
OFFSETS=[(0.,0.),(-.40,-.085),(.35,-.20)]


@lru_cache(None)
def variants():
    learned=read('learned')
    profile=read('motor_search')[-1]['champion']
    contenders={}
    for k,p in enumerate([None,profile]):
        for j,params in enumerate(RULES):
            contenders['fixed'+str(k)+str(j)]=dict(learned,profile=p,rule=params)
        for j,(brake,jump) in enumerate(OFFSETS):
            net=deepcopy(learned)
            net.update(profile=p,offsets=[brake,jump])
            for key,head in net['heads'].items():
                head[-1]+=brake if key.startswith('stop') else jump
            contenders['learned'+str(k)+str(j)]=net
            updated=read('calibrated')
            updated.update(profile=p,offsets=[brake,jump])
            for key,head in updated['heads'].items():
                head[-1]+=brake if key.startswith('stop') else jump
            contenders['reach'+str(k)+str(j)]=updated
    return contenders


def sample(job):
    s,kind,key=job
    net=variants()[key]
    a='rule' if key.startswith('fixed') else 'vista'
    r=episode(s,net,a,hold=kind=='stop_dev')
    return dict(name=s['name'],kind=kind,**{k:r[k] for k in ('n','state','contacts','reason','ok','energy','times')})


def selection(runs):
    good=[r for r in runs if r['kind']=='dev']
    stop=[r for r in runs if r['kind']=='stop_dev']
    fast=sum(r['ok'] for r in good)
    brake=sum(r['ok'] for r in stop)
    harm=sum(r['state'] in ('collision','fallen','unstopped') for r in runs)
    return dict(fast=fast,brake=brake,harm=harm,
        energy=float(np.mean([r['energy'] for r in good if r['ok']])),
        score=fast+brake-.75*harm)


def select(pool):
    contenders=variants()
    # Avoid duplicate physical runs if policy search selected identity.
    keys=list(contenders)
    if contenders['learned10']['profile']==[1.]*7+[0.,0.]:keys=[k for k in keys if k[-2]=='0']
    keys.sort(key=lambda k:['fixed','learned','reach'].index(k[:-2]))
    resume='--resume' in sys.argv
    stats=read('selection') if resume else {}
    if resume:
        assert set(stats)==set(k for k in keys if not k.startswith('reach'))
        keys=[k for k in keys if k.startswith('reach')]
    rows=list((k,s) for k in ('dev','stop_dev') for s in courses(k))
    jobs=[(s,k,key) for key in keys for k,s in rows]
    it=iter(pool.map(sample,jobs))
    for key in keys:
        runs=[next(it) for _ in rows]
        metrics=selection(runs)
        print(key,metrics,flush=True)
        stats[key]=dict(metrics,runs=runs)
        save('selection',stats)
    common=set.intersection(*[{r['name'] for r in g['runs'] if r['ok'] and r['kind']=='dev'} for g in stats.values()])
    for g in stats.values():
        g['commonJ']=float(np.mean([r['energy'] for r in g['runs'] if r['name'] in common]))
    for prefix,file in [(('learned','reach'),'actor'),('fixed','rule')]:
        winner=max((k for k in stats if k.startswith(prefix)),key=lambda k:(stats[k]['score'],stats[k]['brake'],-stats[k]['commonJ']))
        save(file,dict(contenders[winner],selection=winner))
        print(file,winner,flush=True)
    save('selection',stats)


if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed study')
    with ProcessPoolExecutor(int(os.environ.get('D1_VISTA_WORKERS','8'))) as pool:select(pool)
