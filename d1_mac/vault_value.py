"""Fit the two minimum-gap returns on trajectories from a separate train stream."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from .keel_eval import read as archive
from .keel_trial import run
from .vault_course import courses
from .vault_returns import WheelReturns
from .vault_gap import features,unpack,predict

ROOT=Path(__file__).parent/'results/vault'


def save(name,obj):
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/(name+'.json')).write_text(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def collect(row):
    rows=[]
    def capture(s,a,first):
        nonlocal meter,prev
        if first:
            meter=WheelReturns(s)
        else:
            if a.start is not None and a.phase<15:
                age=a.tick-a.start
                if age in (0,4,8,12) or age>12 and age%3==0:
                    rows.append((len(a.events)-1,age,features(a,*prev)))
        prev=(float(s.est.travel[0]),s.est.speed)
    meter=prev=None
    result=run(row,archive('actor')['w'],'keel',capture)
    return dict(name=row['name'],outcome=result['state'],targets=meter.labels(result),samples=rows)


def fit(rows):
    rng=np.random.default_rng(67601)
    data=[(x,r['targets'][i]) for r in rows for i,t,x in r['samples']]
    x=np.array([v for v,y in data])
    y=np.array([y for v,y in data],float)
    basis=rng.normal(0,.33,(56,x.shape[1]))
    bias=rng.normal(0,.46,len(basis))
    z=np.c_[np.ones(len(x)),x,np.tanh(np.einsum('ij,kj->ik',x,basis)+bias)]
    weights=[]
    for j in range(2):
        keep=np.isfinite(y[:,j])
        p=z[keep]
        w=np.linalg.solve(np.einsum('ki,kj->ij',p,p)+np.diag([.001]+[.9]*x.shape[1]+[3.]*len(basis)),np.einsum('ki,k->i',p,y[keep,j]))
        weights.append(w.tolist())
    return dict(basis=basis.tolist(),bias=bias.tolist(),weights=weights,mean=np.nanmean(y,axis=0).tolist(),
                samples=np.isfinite(y).sum(axis=0).tolist(),routes=len(rows))


if __name__=='__main__':
    with ProcessPoolExecutor(7) as pool:
        rows=[]
        for i,r in enumerate(pool.map(collect,courses('value'))):
            rows.append(r)
            if i%16==15:print('value',len(rows),flush=True)
    save('returns',rows)
    net=fit(rows)
    save('gap',net)
    print(net['samples'],net['mean'])
