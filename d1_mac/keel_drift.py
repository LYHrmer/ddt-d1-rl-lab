"""Repeat the published Axis constant-bias probes without the stationary fixture."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib
from pathlib import Path
import numpy as np
from .keel_eval import read,save,prior,simulate
from .keel_policy import ROOT


def probe(job):
    row,code,bias=job
    ax,gy=bias
    episode=dict(row,bias=[ax,0.,0.,0.,gy,0.],drift=[0.]*6)
    return simulate(episode,'keel')


def digest():
    paths=[Path(__file__).with_name('keel_'+n+'.py') for n in ('policy','sensor','trial','drift')]
    paths+=[ROOT/'actor.json',ROOT.parent/'axis/drift.json',ROOT.parent/'axis/calibration.json']
    return {str(p.relative_to(ROOT.parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


if __name__=='__main__':
    old=prior.read('drift')
    calibrated=prior.read('calibration')
    assert old['split']=='dev'
    codes=old['biases']
    archive=digest()
    rows=[]
    with ProcessPoolExecutor(3) as pool:
        it=iter(pool.map(probe,[(g['scene'],k,b) for g in old['rows'] for k,b in codes.items()]))
        for i,g in enumerate(old['rows']):
            rows.append(dict(scene=g['scene'],runs={k:next(it) for k in codes}))
            if i%4==3:print(i+1,flush=True)
    stats={}
    for k in codes:
        runs=[g['runs'][k] for g in rows]
        stats[k]=dict(keel=sum(r['fast'] for r in runs),axis=old['stats'][k]['fast'],
                      fixture=sum(r['runs'][k]['fast'] for r in calibrated['rows']),
                      states=Counter(r['state'] for r in runs),medianRMSE=np.median([r['rmse'] for r in runs],axis=0).tolist())
    assert digest()==archive
    save('drift.json',dict(sha=archive,split='axis_dev',stats=stats,rows=rows))
    print(stats)
