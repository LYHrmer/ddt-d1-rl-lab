"""Long-horizon policy search. Paired full-route returns; never a simulator in inference."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import time,os
import numpy as np
from .prism_data import ROOT,save,read
from .prism_course import courses
from .prism_trial import run
from .axis_trial import reward

BASE=[1.,.44,.19,.12,.11,.20,.18]
BATCH=8
EPOCHS=12
SEED=831144


@lru_cache(maxsize=1)
def frozen():
    return read('net')


def build(mode,params):
    if mode=='rule':
        v=read('rules')[0]
        v['cuts']=np.sort(np.array(v['cuts'])+.16*params[1:]).tolist()
        v['acc']+=float(.30*params[0])
        return v
    return dict(weights=(np.array(BASE)*np.exp(np.clip(params,-2.,2.))).tolist())


def score(job):
    row,mode,params=job
    net=build(mode,params)
    if mode=='prism':net.update(frozen())
    r=run(row,net,mode)
    n=len(r['rails'])
    gap=min(l['gap'] for l in r['rails'])
    dangerous=r['state'] in ('collision','fallen','unstopped')
    q=(reward(row,r)+3.*r['fast']-2.*dangerous+12*min(.06,gap)
       -r['end']['joules']/(275*n)-5*abs(r['end']['y'])-3*r['recovery'])
    return dict(name=row['name'],reward=float(q),fast=r['fast'],state=r['state'],energy=r['end']['joules'],
                gap=gap,contacts=r['contacts'],choices=[e['decision']['index'] for e in r['actions'] if 'decision' in e])


def train(pool):
    train=list(courses('route'))
    dev=list(courses('dev'))
    order=np.random.default_rng(SEED).permutation(len(train)).reshape(EPOCHS,BATCH)
    rng=np.random.default_rng(77243)
    args={'prism':np.zeros(7),'rule':np.zeros(len(read('rules')[0]['table']))}
    choices={k:[v.tolist()] for k,v in args.items()}
    log=[]
    start=time.monotonic()
    for epoch,ids in enumerate(order,1):
        sigma=.7 if epoch<=6 else .43
        noise={k:rng.normal(size=(BATCH,len(v))) for k,v in args.items()}
        jobs=[(train[i],k,v+s*sigma*noise[k][j]) for j,i in enumerate(ids)
              for k,v in args.items() for s in (1.,-1.)]
        trials=list(pool.map(score,jobs,chunksize=4))
        for ix,(k,v) in enumerate(args.items()):
            delta=np.tanh([(a['reward']-b['reward'])*.9
                           for a,b in zip(trials[2*ix::4],trials[2*ix+1::4],strict=True)])
            grad=np.einsum('i,ij->j',delta,noise[k])/BATCH
            v[:]=np.clip(v+.70*grad,-2.,2.)
            if epoch%4==0:choices[k].append(v.tolist())
        log.append(dict(epoch=epoch,runs=trials,params={k:v.tolist() for k,v in args.items()}))
        print('route',epoch,round(time.monotonic()-start,2),flush=True)
    save('route',log)
    keys=[(mode,i) for mode,vs in choices.items() for i,_ in enumerate(vs)]
    # Deduplicate exact matches, never skip any development route.
    unique=list(dict.fromkeys((k,tuple(choices[k][i])) for k,i in keys))
    it=pool.map(score,[(row,k,np.array(v)) for row in dev for k,v in unique],chunksize=len(unique))
    traces={pair:[] for pair in unique}
    for i,row in enumerate(dev):
        for pair in unique:traces[pair].append(next(it))
        if i%8==7:print('dev',i+1,round(time.monotonic()-start,2),flush=True)
    selection={}
    for k in args:
        candidates=[]
        for v in choices[k]:
            trials=traces[k,tuple(v)]
            key=[sum(r['fast'] for r in trials),
                 -sum(r['state'] in ('collision','fallen','unstopped') for r in trials),
                 float(np.mean([r['reward'] for r in trials]))]
            candidates.append(dict(net=build(k,np.array(v)),key=key,trials=trials))
        best=max(candidates,key=lambda r:r['key'])
        winner=best['net'].copy()
        if k=='prism':winner.update(frozen())
        selection[k]=dict(best=candidates.index(best),candidates=candidates)
        save('actor' if k=='prism' else k,winner)
        print(k,[v['key'] for v in candidates],flush=True)
    save('selection',selection)


if __name__=='__main__':
    assert not (ROOT/'lock.json').exists()
    with ProcessPoolExecutor(int(os.environ.get('D1_PRISM_WORKERS','8'))) as pool:train(pool)
