"""Distil fore/aft clearance deficits from training returns to the timing heads.

The same offline return set, candidate budget and developer ranking apply to
all arms. Fitting never sees a development target or an independent scene.
"""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from .vault_gap import unpack,predict
from .vault_fit import MODES,score
from .vault_policy import SHAPE
from .vault_course import courses
from .vault_value import save,read,ROOT


def deficit(model,rows,arm):
    net=unpack(model)
    obs=[]
    for r in rows:
        for i,t,x in r['samples']:
            if t not in (0,8,12):continue
            f,b=r['targets'][i]
            if f is None or b is None:
                if b==0.:y=.62
                elif f==0.:y=-.62
                else:continue
            else:
                # Shift load later if the rear axle earned less clearance.
                y=float(np.clip((f-b-.008)/.128,-.62,.62))
            front,rear=predict(net,x)
            u=[1.,x[4]*1.25,(model['mean'][0]-front)*24,
               (model['mean'][1]-rear)*24,x[11]*1.5,x[2]*1.25]
            if arm=='rule':u[2:]=[0.]*4
            obs.append((np.clip(u,-1.,1.),y,2. if min(z for z in (f,b) if z is not None)<.02 else 1.))
    a,y,s=map(np.asarray,zip(*obs))
    return np.linalg.solve(np.einsum('ni,n,nj->ij',a,s,a)+9.*np.eye(6),np.einsum('ni,n,n->i',a,s,y))


def proposals(base):
    w=np.reshape(base['w'],SHAPE)
    d=deficit(read('gap'),read('returns'),base['mode'])
    for gain in (.72,1.35):
        v=w.copy()
        v[0]=.35*w[0]-.23*gain*d
        v[1]=.15*w[1]+gain*d
        if base['mode']=='shared':
            v[6:8]-=.32*gain*d
        else:
            v[7]-=.75*gain*d
            v[5]-=.36*gain*d
        yield dict(mode=base['mode'],seed=base['seed'],epoch=base['epoch'],
                   gain=gain,w=np.clip(v,-1.45,1.45).ravel().tolist())


def select(pool,arm):
    base=max((v for v in read('candidates') if v['mode']==arm),key=lambda v:v['quality'])
    batch=[base]
    for c in proposals(base):
        rs=list(pool.map(score,[(row,c['w'],arm,True) for row in courses('dev')]))
        c['dev']=rs
        c['quality']=[sum(r[1] for r in rs),-sum(r[2] in ('collision','fallen','unstopped') for r in rs),
                      float(np.mean([r[0] for r in rs]))]
        batch.append(c)
        print(arm,c['gain'],c['quality'],flush=True)
    best=max(batch,key=lambda v:v['quality'])
    save('selection_'+arm,batch)
    save('actor' if arm=='vault' else arm,{k:v for k,v in best.items() if k!='dev'})
    print('final',arm,best.get('gain',0),best['quality'],flush=True)


if __name__=='__main__':
    assert not (ROOT/'lock.json').exists()
    with ProcessPoolExecutor(4) as pool:
        for arm in sys.argv[1:] or MODES:select(pool,arm)
