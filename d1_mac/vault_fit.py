"""Paired episodic policy gradients. Keel base and gap-return estimator fixed."""
from concurrent.futures import ProcessPoolExecutor
import time,sys
import numpy as np
from .vault_value import save,read,ROOT
from .vault_course import courses
from .vault_policy import initial,SHAPE,PAIRS
from .vault_trial import run,reward

MODES=('vault','rule','shared')
SEED=710932
EPOCHS=16
BATCH=8


def score(job):
    row,w,arm,dev=job
    r=run(row,w,arm,detail=dev)
    n=len(r['rails'])
    gap=min(l['gap'] for l in r['rails'])
    front,rear=np.min(r['wheelMin'],axis=0)
    # Full trajectory reward only; no per-step measurements reach the policy.
    q=reward(row,r)-6*min(abs(r['end']['y']),.5)-10*r['alignment']
    q+=18*min(.058,gap)+21*min(.065,rear)+12*min(.055,front)
    q-=r['end']['joules']/(185*n)
    if r['state'] in ('collision','fallen','unstopped'):q-=3
    return [float(q),r['fast'],r['state'],r['end']['joules'],gap,float(front),float(rear)]


def main():
    start=time.monotonic()
    train=list(courses('train'))
    dev=list(courses('dev'))
    assert len(train)==EPOCHS*BATCH
    assert not (ROOT/'lock.json').exists()
    resume=sys.argv[1:]==['--repeat-shared']
    log=[v for v in read('training') if v['mode']!='shared'] if resume else []
    candidates=[v for v in read('candidates') if v['mode']!='shared'] if resume else []
    if resume:assert len(log)==2*EPOCHS and len(candidates)==8
    with ProcessPoolExecutor(8) as pool:
        for mode in (('shared',) if resume else MODES):
            rng=np.random.default_rng(SEED)
            ids=rng.permutation(len(train)).reshape(EPOCHS,BATCH)
            w=initial(mode).reshape(SHAPE)
            # Same bounded prior and matched noise, scenes, optimizer and budget.
            for epoch,indices in enumerate(ids,1):
                z=rng.normal(size=(BATCH,*SHAPE))
                if mode=='rule':z[:,:,2:]=0.
                if mode=='shared':
                    for a,b in PAIRS:z[:,b]=z[:,a]
                scale=np.array([.46,.88,.50,.50,.68,.86,.94,.94,.68,.68,.58,.58])[:,None]
                # A tied head must share the actual displacement too, not
                # just the draw before parameter-wise scaling.
                if mode=='shared':
                    for a,b in PAIRS:
                        scale[a]=scale[b]=(scale[a]+scale[b])*.5
                        assert np.array_equal(scale[a]*z[:,a],scale[b]*z[:,b])
                sigma=.155 if epoch<=10 else .078
                jobs=[(train[i],(w+sign*sigma*scale*d).ravel(),mode,False)
                      for i,d in zip(indices,z) for sign in (1,-1)]
                rs=list(pool.map(score,jobs))
                delta=np.tanh([.92*(a[0]-b[0]) for a,b in zip(rs[::2],rs[1::2])])
                grad=np.einsum('i,ijk->jk',delta,z)/BATCH
                step=.085 if epoch<=10 else .043
                norm=max(.065,np.sqrt(np.mean(np.square(grad[:,:2] if mode=='rule' else grad))))
                w=np.clip(w+scale*grad*step/norm,-1.45,1.45)
                if mode=='shared':
                    for a,b in PAIRS:assert np.array_equal(w[a],w[b])
                log.append(dict(mode=mode,epoch=epoch,ids=indices.tolist(),scores=rs))
                save('training',log)
                print(mode,epoch,sum(r[1] for r in rs),round(time.monotonic()-start,1),flush=True)
                if epoch%4==0:
                    rs=list(pool.map(score,[(row,w.ravel(),mode,True) for row in dev]))
                    quality=[sum(r[1] for r in rs),-sum(r[2] in ('collision','fallen','unstopped') for r in rs),
                             float(np.mean([r[0] for r in rs]))]
                    candidates.append(dict(mode=mode,seed=SEED,epoch=epoch,w=w.ravel().tolist(),quality=quality,dev=rs))
                    save('candidates',candidates)
                    print('dev',mode,epoch,quality,flush=True)
            best=max((v for v in candidates if v['mode']==mode),key=lambda v:v['quality'])
            save('actor' if mode=='vault' else mode,{k:v for k,v in best.items() if k!='dev'})
            print('selected',mode,best['epoch'],best['quality'],flush=True)


if __name__=='__main__':main()
