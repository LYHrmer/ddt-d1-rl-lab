"""Independently reconstruct all ES updates, without matrix multiplication."""
import numpy as np
from .forge_train import SEEDS,SIZE,scale,start
from .forge_course import courses
from .forge_data import ROOT,read,save

def audit(seed):
    rng=np.random.default_rng(seed)
    sources=list(courses('train'))
    low=[s for s in sources if s['speed']<1.94]
    high=[s for s in sources if s['speed']>2.235]
    mid=[s for s in sources if 1.94<=s['speed']<=2.235]
    stops=[s for s in courses('stop_train') if len(s['sequence'])>1]
    theta=start();momentum=np.zeros_like(theta)
    rows=read('training_'+str(seed))
    assert len(rows)==36
    errors=[]
    for row in rows:
        warm=row['epoch']<=12
        names=[]
        for group,n in ([(low,8),(high,4)] if warm else [(low,5),(high,4),(mid,1),(stops,2)]):
            names.extend(group[i]['name'] for i in rng.choice(len(group),n,replace=False))
        step=scale()
        step[-13:]*=0. if warm else 1.45
        eps=rng.normal(size=(len(names),SIZE))
        scores=[]
        for name,a,b in zip(names,row['trials'][::2],row['trials'][1::2]):
            assert a['name']==b['name']==name
            diff=a['score']-b['score']
            if a['ok'] and b['ok']:diff-=.009*(a['energy']-b['energy'])/len(a['clean'])
            scores.append(np.tanh(diff/1.2))
        momentum=momentum*.52+np.einsum('i,ij->j',scores,eps)/12
        theta=theta+(.87 if warm else .71)*row['sigma']*step*momentum
        err=float(np.max(np.abs(theta-row['w'])))
        assert np.isfinite(err) and err<1e-12
        errors.append(err)
    return dict(seed=seed,epochs=len(errors),maxError=max(errors),trials=24*len(errors))
if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    r=[audit(s) for s in SEEDS]
    print(r)
    save('reconstruction',r)
