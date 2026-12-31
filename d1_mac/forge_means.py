"""Fit all replacement motor heads solely on the train distribution."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from .forge_course import courses
from .nova_trial import run
from .forge_policy import Forge
from .forge_data import read,save,ROOT

@lru_cache(None)
def weights():return read('final')

def sample(scene):
    hidden=[];actions=[];deltas=[]
    def tap(a,u,base,x):
        hidden.append(a.h.copy())
        actions.append([a.tick-a.start,*u])
        deltas.append([*abs(u-base)])
    def hook(s,a,first):
        if first:a.observe_motor=tap
    r=run(scene,weights(),'forge',trace=hook,controller=Forge)
    return hidden,actions,deltas,[e['extra'] for e in r['actions']]

def fit(pool):
    scenes=list(courses('train'))[:128]+list(courses('stop_train'))[:48]
    h,u,du,lead=[np.asarray([s for row in rows for s in row]) for rows in zip(*pool.map(sample,scenes))]
    ages=u[:,0].astype(int)
    v=u[:,1:]
    c=h[np.random.default_rng(108331).choice(len(h),24,replace=False)]
    for _ in range(30):
        labels=np.argmin((c*c).sum(1)-2*np.einsum('ij,kj->ik',h,c),axis=1)
        c=np.array([h[labels==i].mean(0) for i in range(len(c))])
    means=[v[labels==i].mean(0).tolist() for i in range(len(c))]
    bank=dict(centres=c.tolist(),means=means,all=v.mean(0).tolist(),difference=du.mean(0).tolist(),
              lead=float(np.mean(lead)),count=len(h),scenes=len(scenes),
              ticks=[v[ages==i].mean(0).tolist() for i in range(ages.max()+1)])
    save('averages',bank)
    print('trained replacement controls',len(h),bank['lead'],flush=True)

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    with ProcessPoolExecutor(8) as pool:fit(pool)
