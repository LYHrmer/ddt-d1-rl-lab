from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .apex_exit_fit import base
from .apex_exit import Handoff
from .apex_exit_course import samples
from .apex_trial import run
from .apex_data import save,read,ROOT

def sample(s):
    h=[];u=[]
    def collect(world,actor,first):
        if not first and actor.stage=='gru' and not actor.veto:
            h.append(actor.h.copy())
            u.append(actor.effects[-1][2:])
    r=run(s,dict(base(),terminal=read('exit_actor')),'handoff',collect,True,Handoff)
    assert len(h)==len(u)==r['steps']
    return h,u,[e[1] for e in r['decisions']]

def fit():
    if (ROOT/'exit_lock.json').exists():raise RuntimeError('sealed')
    with ProcessPoolExecutor(4) as pool:
        z=list(pool.map(sample,samples('train')))
    h,u,opt=[np.asarray([s for row in rows for s in row]) for rows in zip(*z)]
    c=h[np.random.default_rng(108331).choice(len(h),24,replace=False)]
    for _ in range(30):
        labels=np.argmin((c*c).sum(1)-2*np.einsum('ij,kj->ik',h,c),axis=1)
        c=np.array([h[labels==i].mean(0) for i in range(len(c))])
    means=[u[labels==i].mean(0).tolist() for i in range(len(c))]
    save('exit_means',dict(option=opt.mean(0).tolist(),centres=c.tolist(),means=means,count=len(h)))
    print(len(h),flush=True)

if __name__=='__main__':fit()
