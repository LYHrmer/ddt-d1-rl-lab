"""Independently rerun the first on-policy batch and reconstruct three updates."""
from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np
from .cedar_data import read,save
from .cedar_train import GAMMA,rollout,scale,schedule,start,optimize,key


def verify(workers):
    group=next(schedule())
    states={k:start(k) for k in GAMMA}
    init=states['policy'][-1]()
    assert all(s[-1]()==init for s in states.values())
    jobs=[(r,init,seed,p,scale(1),flag) for r,flag,seed in group for p in (1,-1)]
    with ProcessPoolExecutor(workers) as pool:batch=list(pool.map(rollout,jobs))
    stats={}
    for kind,gamma in GAMMA.items():
        original=read('train_'+kind)[0]
        trials=[r[0] for r in batch]
        assert trials==original['trials']
        assert key(trials)==original['key']
        s=optimize(states[kind],batch,scale(1),gamma)
        assert s==original['stats']
        current=states[kind][-1]()
        assert current==original['net']
        stats[kind]=dict(ticks=s['ticks'],returns=s['avgReturn'],steps=len(s['updates']),
            changed=[int(np.count_nonzero(np.array(a)!=b)) for a,b in zip(init['model'],current['model'])])
    assert stats['policy']['returns']!=stats['short']['returns']
    assert states['short'][-1]()!=states['policy'][-1]()
    result=dict(trials=len(batch),exactReproduction=True,updates=stats)
    save('update_check',result)
    print(result)


if __name__=='__main__':verify(int(os.environ.get('D1_CEDAR_WORKERS','2')))
