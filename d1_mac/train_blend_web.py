"""Cross-fitted, state-dependent horizon weights and measured tangential-force values."""
import argparse
import json
from pathlib import Path

import numpy as np

from .train_horizon_web import targets
from .train_split_value import forest

PRIOR=np.array([.25,.35,.40])
COLUMNS=[2,3,4,5,6,7,8,11,12,13,14,15,21,22]
SEED=7389245
N=20


def support(r):
    """Use N s of positive and negative axle force and squared-force integrals."""
    f,b,bf,br,opposed,f2,b2=r['traction']
    # Reward useful push but not a large pair of mutually cancelling commands.
    # Penalize excessive dependence on the rear, not axle selection counts.
    return .012*(f+b)-.036*max(b-f,0.)-.032*(bf+br)-.048*opposed-.00006*(f2+b2)


def traction(s):
    values=np.array([[support(a[h]) for a in s['arms']] for h in ('short','medium','full')])
    return (values[:,1:]-values[:,:1]).ravel()


def softmax(y):
    z=np.exp(y-y.max(axis=1,keepdims=True))
    return z/z.sum(axis=1,keepdims=True)


def heads(x,y):
    return [forest(x,v,True,SEED+i,balance=True)[:N] for i,v in enumerate(y.T)]


def predict(trees,x):
    y=np.zeros(len(x))
    for i,row in enumerate(x):
        for node in trees:
            while isinstance(node,list):
                node=node[2 if row[node[0]]<=node[1] else 3]
            y[i]+=node
    return y/len(trees)


def checked_product(a,b):
    # Accelerate sometimes reports spurious IEEE status flags after GEMM.
    # Check the actual product against an independent tensor contraction.
    with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
        product=a@b
    reference=np.einsum('ij,jk->ik',a,b)
    if not np.isfinite(product).all() or not np.allclose(product,reference,rtol=1e-11,atol=1e-11):
        raise ArithmeticError('Inconsistent horizon gate product')
    return product


def gate(x,labels,fold):
    # Fit only on out-of-fold value predictions. All four surfaces that
    # share a speed curve and all perturbations of a parent stay together.
    estimates=np.zeros_like(labels)
    for i in range(4):
        test=fold==i
        for j,trees in enumerate(heads(x[~test],labels[~test])):
            estimates[test,j]=predict(trees,x[test])
    # The targets prefer the better final traversal, with explicit attention
    # to large differences and short-vs-long disagreements.
    value=(.67*estimates[:,:6]+.33*estimates[:,6:]).reshape(-1,3,2)
    q=np.concatenate([np.zeros((*value.shape[:2],1)),value],axis=2)
    utility=labels[:,:6]+labels[:,6:]
    target=np.column_stack([np.zeros(len(x)),utility[:,4:]])
    strength=np.ptp(target,axis=1)
    focus=np.clip(strength/.25,.05,1.)*(1.+(strength>=4))
    target=softmax(np.clip(target/.5,-25,25))
    inp=x[:,COLUMNS]
    mu=inp.mean(axis=0)
    scale=inp.std(axis=0).clip(.03)
    z=np.clip((inp-mu)/scale,-3,3)
    w=np.zeros((len(COLUMNS),3))
    for _ in range(500):
        p=softmax(np.log(PRIOR)+checked_product(z,w))
        out=softmax(6*np.einsum('nh,nha->na',p,q))
        grad=6*np.einsum('na,nha->nh',out-target,q)
        gradient=p*(grad-(grad*p).sum(1,keepdims=True))
        w-=.12*((checked_product(z.T,focus[:,None]*gradient))/focus.sum()+.012*w)
    return dict(columns=COLUMNS,center=mu.tolist(),scale=scale.tolist(),matrix=w.tolist(),
                prior=PRIOR.tolist())


def fit(out):
    trials=[r for k in ('labels','extra') for i in range(3)
            for r in json.loads((out/f'{k}{i}.json').read_text())]
    trials.sort(key=lambda t:t['index'])
    if [t['index'] for t in trials]!=list(range(314)):
        raise ValueError('Incomplete or duplicate training runs')
    prev=json.loads(Path(__file__).with_name('results').joinpath('grip_horizon_web/paired.json').read_text())
    failed=[c for c in prev['rows'] if not c['horizon']['passed']]
    families=[t['c']['speed'] for t in trials]
    start=128+sum(c['i']>=128 for c in failed)
    families[start:start+3*len(failed)]=[c['speed'] for c in failed]*3
    groups={v:i%4 for i,v in enumerate(sorted(set(families)))}
    fold=np.array([groups[v] for t,v in zip(trials,families,strict=True) for _ in t['samples']])
    rows=[s for t in trials for s in t['samples']]
    x=np.asarray([s['x'] for s in rows])
    y=np.stack([np.r_[targets(s),traction(s)] for s in rows])
    assert x.shape[1]==26 and np.isfinite(x).all() and np.isfinite(y).all()
    model=dict(version=1,heads=heads(x,y),gate=gate(x,y,fold))
    changed=[s for s in rows if len({a['full']['passed'] for a in s['arms']})>1]
    report=dict(trajectories=len(trials),decisions=len(rows),branches=3*len(rows),outcomeChanged=len(changed),
                high=(abs(y)>=.1).sum(axis=0).tolist(),foldSizes=np.bincount(fold).tolist())
    print(report)
    report['trials']=[dict(index=t['index'],c=t['c'],traction=t['traction'],fold=groups[v],
         rows=[dict(ticks=s['ticks'],policy=s['policy'],motion=targets(s).tolist(),
             force=traction(s).tolist(),passed=[a['full']['passed'] for a in s['arms']])
             for s in t['samples']]) for t,v in zip(trials,families,strict=True)]
    report['presets']=[t for t in trials if t['index']<128 and t['index'] in {c['i'] for c in failed}]
    for name,data in [('heads',model),('training',report)]:
        (out/f'{name}.json').write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    fit(p.parse_args().out)
