"""Paired policy search on the actual six-second stopping outcome."""
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .pivot_course import courses
from .pivot_trial import run
from .span_stop import stopped,sustain
from .pivot_data import ROOT,read,save


def test(spec):
    scene,w=spec
    cell=[]
    def trace(s,a,first):
        if first:cell.extend([s,a])
    net=read('init')
    if w is not None:net['stopping']=w
    r=run(scene,net,'brake_fit',trace)
    hold=sustain(*cell,r)
    pair=len(scene['sequence'])==2
    good=stopped(dict(scene=scene,runs={'r':r},holds={'r':hold}),'r',pair)
    b=r['brake']
    R=(15.*good-7*(r['state'] in ('collision','fallen','unstopped') or hold.get('state') in ('collision','moved'))
       +min(hold.get('minGap',0.),1.5)*2.5-2.*r['peak']-r['end']['joules']/300.)
    return dict(name=scene['name'],ok=good,state=r['state'],reason=r['reason'],hold=hold,
                gap=b['margin'] if b else None,reward=float(R),peak=r['peak'],energy=r['end']['joules'])


if __name__=='__main__':
    assert not (ROOT/'lock.json').exists()
    rng=np.random.default_rng(73097633)
    theta=np.zeros((2,8))
    theta[0,:2]=[.72,-1.23]
    theta[1,4]=-.15
    t=time.time()
    train=list(courses('stop_train'))
    dev=list(courses('stop_dev'))
    saved=[None,theta.tolist()]
    log=[]
    with ProcessPoolExecutor(2) as pool:
        for j,ids in enumerate(rng.permutation(len(train)).reshape(12,8),1):
            eps=rng.normal(size=(8,2,8))
            trials=list(pool.map(test,[(train[i],(theta+sign*.33*d).tolist())
                for i,d in zip(ids,eps) for sign in (1.,-1.)],chunksize=2))
            dr=np.tanh([4.*(a['reward']-b['reward']) for a,b in zip(trials[::2],trials[1::2])])
            theta+=.52*np.einsum('i,ijk->jk',dr,eps)/8.
            log.append(dict(step=j,runs=trials,params=theta.tolist()))
            if j%4==0:saved.append(theta.tolist())
            print('brake',j,sum(z['ok'] for z in trials),round(time.time()-t),flush=True)
        results=list(pool.map(test,[(s,v) for s in dev for v in saved],chunksize=len(saved)))
    candidates=[]
    for i,w in enumerate(saved):
        g=results[i::len(saved)]
        key=[sum(r['ok'] for r in g),float(np.mean([r['reward'] for r in g]))]
        candidates.append(dict(w=w,key=key,trials=g))
    # Compare adaptive ramps against the legacy ramp (candidate zero).
    best=max(range(1,len(saved)),key=lambda i:candidates[i]['key'])
    print('dev',best,[v['key'] for v in candidates])
    save('stop_training',dict(train=log,dev=candidates,best=best))
    save('stopping',saved[best])
