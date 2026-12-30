"""Fit replacement interventions strictly on training rollouts of the frozen actor."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from .apex_course import courses
from .apex_trial import run
from .apex_data import read,save,ROOT

@lru_cache(None)
def weights():
    return read('final')

def sample(scene):
    hidden=[];actions=[];signals=[];end=[];held=[]
    def hook(s,a,first):
        if not first:return
        held.append(a)
        a.optical_log=signals
        def record(t,x,z,out):
            end.append(out[-1])
            if out[-1]<=0.:
                hidden.append(a.h.copy())
                actions.append([t-a.start])
        a.record=record
    r=run(scene,weights(),trace=hook)
    assert len(hidden)==len(held[0].effects)
    actions=[e[1:] for e in held[0].effects]
    return hidden,actions,signals,end,[e[1] for e in r['decisions']],[v[-1] for v in r['proposals']],[e['duration'] for e in r['actions'] if 'duration' in e]

def fit(pool):
    scenes=list(courses('train'))[:128]+list(courses('stop_train'))[:48]
    h,u,opt,end,options,lead,duration=[np.asarray([s for row in rows for s in row]) for rows in zip(*pool.map(sample,scenes))]
    ages=u[:,0].astype(int)
    v=u[:,1:]
    c=h[np.random.default_rng(108331).choice(len(h),24,replace=False)]
    for _ in range(30):
        labels=np.argmin((c*c).sum(1)-2*np.einsum('ij,kj->ik',h,c),axis=1)
        c=np.array([h[labels==i].mean(0) for i in range(len(c))])
    means=[v[labels==i].mean(0).tolist() for i in range(len(c))]
    bank=dict(option=options.mean(axis=0).tolist(),centres=c.tolist(),means=means,all=v.mean(0).tolist(),release=end.mean(),lead=lead.mean(),
              duration=int(np.median(duration)),optical=opt.mean(0).tolist(),count=len(h),scenes=len(scenes),
              ticks=[v[ages==i].mean(0).tolist() for i in range(ages.max()+1)])
    save('averages',bank)
    print('trained replacement controls',len(h),bank['duration'],flush=True)

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    with ProcessPoolExecutor(8) as pool:fit(pool)
