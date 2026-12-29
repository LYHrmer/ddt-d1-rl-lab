"""Matched intervention on first sight of a well-tracked approach."""
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from .pivot_data import ROOT,save,read
from .pivot_course import courses
from .lever_trial import run
from .span_stop import stopped,sustain


def collect(job):
    i,scene=job
    anchor='next' if i%3==2 or (i%3==0 and i%2) else 'approach'
    item=dict(name=scene['name'],anchor=anchor)
    trials=[]
    for choice in range(3):
        store=[]
        def trace(s,a,first):
            if first:store.extend([s,a])
        r=run(scene,(anchor,choice),'branch',trace)
        s,a=store
        if not a.effects:
            assert not choice
            return dict(item,reason=r['reason'],state=r['state'],contacts=r['contacts'])
        z,=a.effects
        if not choice:item.update(tick=z['tick'],x=z['x'])
        assert z['tick']==item['tick'] and z['x']==item['x'] and z['index']==choice
        h=sustain(s,a,r)
        safe=stopped(dict(runs={'a':r},holds={'a':h},scene=scene),'a',anchor=='next')
        trials.append(dict(fast=r['fast'],safe=safe,reason=r['reason'],state=r['state'],contacts=r['contacts'],
                           hold=h,energy=r['end']['joules']))
    return dict(item,runs=trials)


def fit(rows):
    # Fit separate continuation values for go, decelerate, and brake.
    # Only optical dimensional evidence enters this head. No post-event labels at inference.
    x=[];y=[]
    for r in rows:
        if 'runs' not in r:continue
        z=r['x']
        x.append([1.,z[15]/4.,max(0.,(z[9]-.135)*16),max(0.,(z[12]-.190)*16)])
        y.append([8.*v['fast']+(1.+1.5*float(i==2))*v['safe']-3.*(v['state'] in ('collision','fallen','unstopped') or v['hold'].get('state') in ('collision','moved'))
                  for i,v in enumerate(r['runs'])])
    x,y=np.array(x),np.array(y)
    w=np.linalg.solve(x.T@x+np.diag([.03,.4,2.,2.]),x.T@y)
    print(len(x),'brake returns',w.round(3),'choice',np.bincount((x@w).argmax(1)),flush=True)
    return w.T.tolist()


if __name__=='__main__':
    assert not (ROOT/'lock.json').exists()
    start=time.monotonic()
    rows=[]
    with ProcessPoolExecutor(6) as pool:
        for r in pool.map(collect,enumerate(courses('halt'))):
            rows.append(r)
            if not len(rows)%12:print(len(rows),round(time.monotonic()-start),flush=True)
    save('halt',rows);save('braking',fit(rows))
