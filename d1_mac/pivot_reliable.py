"""Test whether shared nonlinear estimates overfit sparse, stage-specific interventions.

Train only from matched histories. The forecaster is a two-output robust readout of
squashed observations and recurrent features, with delete-group resampling.
"""
from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np
from .pivot_gate import critic,advantage,job,key
from .pivot_course import courses
from .pivot_data import ROOT,read,save


def expert(x,target,strength):
    mu=x.mean(0)
    scale=x.std(0).clip(.1)
    # The first feature is a constant. Fit its coefficient as the intercept.
    hidden=np.tanh(.72*((x-mu)/scale).clip(-3.,3.))
    heads=[]
    for preload in (True,False):
        mask=(x[:,1]>=.5)==preload
        a=hidden[mask].copy()
        a[:,0]=1.
        y=target[mask]
        weights=1+.55*abs(y)
        # Pseudo-Huber iteratively reweighted least squares. Every failed
        # trajectory is retained. Rare outcomes retain a larger base weight.
        for _ in range(5):
            gram=np.einsum('ij,ik,i->jk',a,a,weights)
            rhs=np.einsum('ij,i->j',a,weights*y)
            h=np.linalg.solve(gram+np.diag([1.]+[strength]*47),rhs)
            weights=(1+.55*abs(y))/np.sqrt(1+((y-np.einsum('ij,j->i',a,h))/.25)**2)
        heads.append(h)
    w=np.array(heads)
    b=w[:,0].copy()
    w[:,0]=0.
    assert np.isfinite(w).all() and np.isfinite(b).all()
    return dict(mu=mu.tolist(),scale=scale.tolist(),layers=[
        [(.72*np.eye(48)).tolist(),[0.]*48],[w.tolist(),b.tolist()]])


def committee(x,y,strength):
    # A full fit and four delete-group replicates.
    fold=np.random.default_rng(71123).permutation(len(x))%4
    return [expert(x[fold!=i],y[fold!=i],strength) for i in (-1,0,1,2,3)]


def fit():
    assert not (ROOT/'lock.json').exists()
    rows=[r for r in read('match') if 'runs' in r]
    cf=read('crossfit')
    assert all(r['name']==v['name'] and (r['x'][1]==1.)==(r['anchor']=='first')
               for r,v in zip(rows,cf,strict=True))
    x=np.array([r['x'] for r in rows])
    y=np.array(list(map(advantage,rows)))
    idx=np.array([v['fold'] for v in cf])
    def metric(p):
        def section(t):
            d=t&(abs(y)==1)
            return dict(n=int(sum(t)),mae=float(np.mean(abs(y[t]-p[t]))),
                        different=int(sum(d)),correct=int(sum(y[d]*p[d]>0)))
        return dict(first=section(x[:,1]==1),next=section(x[:,1]==0),all=section(idx>=0))
    trials=[]
    for strength in (32.,128.,512.):
        p=np.zeros(len(x))
        for i in range(4):
            t=idx!=i
            models=committee(x[t],y[t],strength)
            p[~t]=[critic(models,z) for z in x[~t]]
        trials.append(dict(strength=strength,pred=p.tolist(),metrics=metric(p)))
    best=min(trials,key=lambda v:v['metrics']['all']['mae'])
    save('specialist',dict(shared=metric(np.array([v['prediction'] for v in cf])),
        zero=metric(np.zeros(len(y))),trials=trials,best=trials.index(best),
        critic=committee(x,y,best['strength'])))
    print('crossfit',best['strength'],best['metrics'],flush=True)


def confirm():
    assert not (ROOT/'lock.json').exists()
    s=read('selection')['policy']
    net=s['candidates'][s['best']]['net']
    # Do not optimize a fresh cutoff for the alternative. Positive predicted
    # gain activates proportional feedback. Original cutoff stays calibrated.
    options=[net,dict(net,critic=read('specialist')['critic'],cut=0.)]
    args=[(r,m,'learn',False) for r in courses('confirm') for m in options]
    with ProcessPoolExecutor(int(os.environ.get('D1_PIVOT_WORKERS','8'))) as pool:
        trials=list(pool.map(job,args,chunksize=2))
    values=[dict(trials=trials[i::2],key=key(trials[i::2])) for i in range(2)]
    winner=max(range(2),key=lambda j:values[j]['key'])
    print('confirm',winner,[v['key'] for v in values],flush=True)
    save('confirmation',dict(best=winner,candidates=values))
    save('alternate',options[1-winner])
    save('actor',options[winner])


if __name__=='__main__':
    fit()
    confirm()
