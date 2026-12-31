"""Learn axle traction jointly with the frozen direct decoder from paired returns."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from .forge_train import metrics,one,SEEDS
from .forge_data import read,save,ROOT
from .forge_course import courses
from .forge_refine import actor,candidates
from .forge_dev import report
from .forge_policy import Forge
from .nova_trial import run
from .span_stop import sustain

@lru_cache(None)
def prior():return actor(candidates()[read('selection')['chosen']])

def deploy(weights):
    w=prior()
    return dict(w,forge=dict(w['forge'],power=np.asarray(weights).reshape(2,12).tolist()))

def trial(job):
    scene,w,stop=job
    held=[]
    def capture(s,a,init):
        if init:held.extend([s,a])
    r=run(scene,deploy(w),'forge',capture,True,Forge)
    h=sustain(*held,r) if stop else None
    return metrics(scene,r,stop,h)

def learn(pool,seed):
    rng=np.random.default_rng(seed+831)
    rows=list(courses('train'))+list(courses('route'))
    slow=[s for s in rows if s['speed']<1.94]
    fast=[s for s in rows if s['speed']>2.235]
    stops=[s for s in courses('stop_train') if len(s['sequence'])>1]
    def sample(a,n):return [a[i] for i in rng.choice(len(a),n,replace=False)]
    w=np.zeros(24)
    unit=np.tile([.26,.29,.11,.12,.14,.18,.17,.20,.12,.16,.13,.12],2)
    momentum=np.zeros(24)
    log=[]
    for epoch in range(1,21):
        if epoch<=8:batch=[(one(s),False) for s in sample(slow,6)+sample(fast,2)]
        else:batch=[(s,False) for s in sample(slow,4)+sample(fast,2)+sample(rows,1)]+[(sample(stops,1)[0],True)]
        eps=rng.normal(size=(len(batch),len(w)))
        rate=unit*(1. if epoch<=8 else .67 if epoch<=14 else .39)
        results=list(pool.map(trial,[(s,w+sg*rate*e,b) for (s,b),e in zip(batch,eps) for sg in (1,-1)]))
        adv=[]
        for a,b in zip(results[::2],results[1::2]):
            diff=a['score']-b['score']
            if a['ok'] and b['ok']:
                diff-=.023*(a['energy']-b['energy'])/len(a['clean'])
            adv.append(np.tanh(diff/1.3))
        momentum=.45*momentum+np.einsum('i,ij->j',adv,eps)/len(adv)
        w=w+.95*rate*momentum
        log.append(dict(epoch=epoch,weights=w.tolist(),results=results))
        if epoch%5==0:
            save('power_'+str(seed),log)
            print(seed,epoch,int(sum(x['ok'] for x in results)),np.round(w[:2],3),flush=True)

def options():
    z={str(s):np.asarray(read('power_'+str(s))[-1]['weights']) for s in SEEDS}
    z['aggregate']=np.mean(list(z.values()),axis=0)
    z['unchanged']=np.zeros(24)
    return z

def choose(pool):
    z=options()
    scenes=[(s,p=='stop_dev') for p in ('dev','inspect','stop_dev') for s in courses(p)]
    jobs=[(s,w,h) for s,h in scenes for w in z.values()]
    rows={k:[] for k in z}
    for i,r in enumerate(pool.map(trial,jobs,chunksize=len(z))):
        rows[list(z)[i%len(z)]].append(r)
    stats={k:report(v) for k,v in rows.items()}
    assert rows['unchanged']==read('selection')['rows'][read('selection')['chosen']]
    for k,v in stats.items():
        v['joules']=np.mean([a['energy']-b['energy'] for a,b in zip(rows[k][:128],rows['unchanged'][:128])
                              if a['ok'] and b['ok']])
        print(k,v,flush=True)
    def criteria(k):
        v=stats[k]
        return [v['braking'][0],v['rank'][0],-v['joules'],v['rank'][2]]
    winner=max(z,key=criteria)
    save('traction',dict(chosen=winner,summary=stats,rows=rows))
    save('final',deploy(z[winner]))
    print('selected',winner,flush=True)

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    with ProcessPoolExecutor(8) as pool:
        for seed in SEEDS:learn(pool,seed)
        choose(pool)
