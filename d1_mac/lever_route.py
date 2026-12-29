"""Full receding-horizon driving with paired policy perturbations and fixed rules."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import time,os
import numpy as np
from .lever_data import ROOT,save,read
from .lever_course import courses
from .lever_trial import run
from .axis_trial import reward

BASE=[.87,1.11,.56,.65,.42,2.2,1.85,.135,.65,.27]
EPOCHS=12
BATCH=8
SEED=12404279


@lru_cache(maxsize=1)
def frozen():
    return read('paired')


def build(mode,params):
    if mode=='rule':
        tree=read('tree')
        it=iter(params)
        def tune(node):
            if 'feature' not in node:return
            node['cut']+=float(next(it))*node['width']
            tune(node['left'])
            tune(node['right'])
        for stage in ('load','brake'):tune(tree[stage])
        return tree
    return dict(weights=(np.array(BASE)*np.exp(np.clip(params[:10],-1.8,1.8))).tolist(),
                bias=(.085*params[10:17]).tolist(),
                stop=(np.array([.69,.79,.26])*np.exp(.4*params[17:20])).tolist())


def score(job):
    row,mode,params=job
    net=build(mode,params)
    if mode=='lever':net.update(frozen())
    r=run(row,net,mode)
    n=len(r['rails'])
    gap=min(l['gap'] for l in r['rails'])
    severe=r['state'] in ('collision','fallen','unstopped')
    missed=bool(r['contacts'] and r['contacts'][0][0]>=len(r['actions']))
    calf=any('calf' in part for j,part in r['contacts'])
    value=(reward(row,r)+5*r['fast']-4*severe-2*missed-2.3*calf-2*(r['state']=='fallen')+
           18*min(.055,gap)-5*r['recovery']-2*r['peak']-r['end']['joules']/(145*n))
    return dict(name=row['name'],reward=float(value),fast=r['fast'],state=r['state'],energy=r['end']['joules'],
                peak=r['peak'],gap=gap,contacts=r['contacts'],missed=missed,reason=r['reason'],
                effects=[[p['tick'],p['stage'],p['index']] for p in r['effects']])


def train(pool):
    train=list(courses('route'))
    dev=list(courses('dev'))
    order=np.random.default_rng(SEED).permutation(len(train)).reshape(EPOCHS,BATCH)
    rng=np.random.default_rng(10249963)
    args={'lever':np.zeros(20),'rule':np.zeros(max(1,str(read('tree')).count("'feature'")))}
    choices={k:[v.tolist()] for k,v in args.items()}
    log=[]
    start=time.monotonic()
    for epoch,ids in enumerate(order,1):
        sigma=.6 if epoch<=6 else .37
        noise={k:rng.normal(size=(BATCH,len(v))) for k,v in args.items()}
        jobs=[(train[i],k,v+s*sigma*noise[k][j]) for j,i in enumerate(ids)
              for k,v in args.items() for s in (1.,-1.)]
        trials=list(pool.map(score,jobs,chunksize=4))
        for ix,(k,v) in enumerate(args.items()):
            delta=np.tanh([(a['reward']-b['reward'])*.8
                           for a,b in zip(trials[2*ix::4],trials[2*ix+1::4],strict=True)])
            grad=np.einsum('i,ij->j',delta,noise[k])/BATCH
            v[:]=np.clip(v+.65*grad,-1.8,1.8)
            if epoch%4==0:choices[k].append(v.tolist())
        log.append(dict(epoch=epoch,runs=trials,params={k:v.tolist() for k,v in args.items()}))
        print('route',epoch,round(time.monotonic()-start,2),flush=True)
    save('route',log)
    keys=[(mode,i) for mode,vs in choices.items() for i,_ in enumerate(vs)]
    jobs=[(row,k,np.array(choices[k][i])) for row in dev for k,i in keys]
    it=pool.map(score,jobs,chunksize=len(keys))
    traces={pair:[] for pair in keys}
    for i,row in enumerate(dev):
        for pair in keys:traces[pair].append(next(it))
        if i%8==7:print('dev',i+1,round(time.monotonic()-start,2),flush=True)
    selection={}
    for k in args:
        candidates=[]
        for ix,v in enumerate(choices[k]):
            trials=traces[k,ix]
            key=[sum(r['fast'] for r in trials),
                 -sum(r['state'] in ('collision','fallen','unstopped') for r in trials),
                 float(np.mean([r['reward'] for r in trials]))]
            candidates.append(dict(net=build(k,np.array(v)),key=key,trials=trials))
        best=max(candidates,key=lambda r:r['key'])
        winner=best['net'].copy()
        if k=='lever':winner.update(frozen())
        selection[k]=dict(best=candidates.index(best),candidates=candidates)
        save('actor' if k=='lever' else k,winner)
        print(k,[v['key'] for v in candidates],flush=True)
    save('selection',selection)


if __name__=='__main__':
    assert not (ROOT/'lock.json').exists()
    with ProcessPoolExecutor(int(os.environ.get('D1_LEVER_WORKERS','8'))) as pool:train(pool)
