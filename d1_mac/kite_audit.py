"""Recompute every gradient without BLAS. Verify held-out manifest before sealing."""
import numpy as np
from .kite_train import SEED,EPOCHS
from .kite_course import courses,SEEDS
from .kite_data import read,save

def verify(log):
    batches=list(courses('route'))+list(courses('train'))
    stop=list(courses('stop_train'))
    assert len(set(SEEDS.values()))==len(SEEDS)
    rng=np.random.default_rng(SEED)
    scale=np.r_[np.repeat([.004,.005,.012,.004,.005,.012],65),np.repeat([.025,.07,.10,.10],10)]
    mean=np.zeros_like(scale)
    velocity=np.zeros_like(mean)
    err=0.
    for epoch,entry in enumerate(log,1):
        pool=batches
        if epoch<=10:pool=[s for s in pool if len(s['sequence'])==1]
        elif epoch>22:pool=[s for s in pool if len(s['sequence'])>=3]
        names=[pool[i]['name'] for i in rng.choice(len(pool),14,replace=False)]
        names.extend(stop[i]['name'] for i in rng.choice(len(stop),2,replace=False))
        eps=rng.standard_normal((16,430))
        rows=entry['trials']
        assert [r['name'] for r in rows]==[s for s in names for _ in range(2)]
        diff=np.array([u['R']-v['R'] for u,v in zip(rows[::2],rows[1::2])])
        grad=(eps*np.tanh(diff/2.)[:,None]).mean(0)
        velocity=.55*velocity+grad
        mean=.995*mean+(.61 if epoch<=22 else .4)*velocity
        error=np.max(np.abs(np.asarray(entry['theta'])-scale*mean))
        assert error<1.e-12
        err=max(err,error)
    return dict(maxAbsError=float(err),epochs=len(log),branches=32*len(log))

if __name__=='__main__':
    log=read('training')
    report=verify(log)
    print(report)
    if len(log)==EPOCHS:save('gradient_check',report)
