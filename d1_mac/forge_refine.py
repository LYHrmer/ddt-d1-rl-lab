"""Learn a speed-conditioned motor field and forward-looking traction policy."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from .forge_data import ROOT,read,save
from .forge_train import metrics,SEEDS,one
from .forge_course import courses
from .forge_policy import Forge,M,K
from .forge_dev import report
from .nova_trial import run
from .span_stop import sustain

@lru_cache(None)
def base():
    w=read('first')
    r=read('forecast')
    return dict(w,forge=dict(w['forge'],latent=r['decoder'],response=r['response'],reach=r['reach']))

def actor(opt):
    net=base()
    return dict(net,forge=dict(net['forge'],refine=list(opt)))

def experiment(job):
    scene,opt,stop=job
    hold=[]
    def capture(s,a,init):
        if init:hold.extend([s,a])
    r=run(scene,actor(opt),'forge',capture,True,Forge)
    held=sustain(*hold,r) if stop else None
    return metrics(scene,r,stop,held)

def step_size():
    return np.r_[np.tile([.04,.043,.13,.045,.046,.135],K),
        [.27,.24,.30,.33,.32,.18,.24,.19,.29],
        [.006,.009,.005,.004,.006,.004,.003,.006,.005],
        [.14,.25,.25]]

def train(pool,seed):
    rng=np.random.default_rng(seed+13)
    train=list(courses('train'))+list(courses('route'))
    stops=[s for s in courses('stop_train') if len(s['sequence'])>1]
    low=[s for s in train if s['speed']<1.94]
    high=[s for s in train if s['speed']>2.235]
    both=list(courses('probe'))
    def sample(group,n):return [group[i] for i in rng.choice(len(group),n,replace=False)]
    rate=step_size()
    opt=np.zeros_like(rate)
    momentum=opt.copy()
    log=[]
    for i in range(24):
        if i<6:
            rows=[(one(s),False) for s in sample(low,6)+sample(high,2)]
        else:
            rows=[(s,False) for s in sample(low,3)+sample(high,3)+sample(both,1)]+[(sample(stops,1)[0],True)]
        delta=rng.normal(size=(len(rows),len(rate)))
        sigma=1. if i<12 else .57
        result=list(pool.map(experiment,[(s,opt+sign*sigma*rate*d,h) for (s,h),d in zip(rows,delta) for sign in (1,-1)]))
        adv=[]
        for a,b in zip(result[::2],result[1::2]):
            diff=a['score']-b['score']
            if a['ok'] and b['ok']:
                diff-=.024*(a['energy']-b['energy'])/len(a['clean'])
            adv.append(np.tanh(diff/.86))
        momentum=.46*momentum+np.einsum('i,ij->j',adv,delta)/len(adv)
        opt=opt+.71*rate*sigma*momentum
        log.append(dict(epoch=i+1,weights=opt.tolist(),returns=result))
        if (i+1)%6==0:
            save('refine_'+str(seed),log)
            print(seed,i+1,sum(t['ok'] for t in result),round(np.mean(abs(np.array(adv))),2),flush=True)

def candidates():
    logs={str(s):read('refine_'+str(s)) for s in SEEDS}
    assert all(len(l)==24 for l in logs.values())
    out={'decoder':np.zeros_like(step_size())}
    for i in (12,24):
        out['blend'+str(i)]=np.mean([z[i-1]['weights'] for z in logs.values()],0)
    out.update({k:np.array(t[-1]['weights']) for k,t in logs.items()})
    return out

def select(pool):
    choices=candidates()
    scenes=[(s,p=='stop_dev') for p in ('dev','inspect','stop_dev') for s in courses(p)]
    jobs=[(s,w,h) for s,h in scenes for w in choices.values()]
    data={k:[] for k in choices}
    for i,record in enumerate(pool.map(experiment,jobs,chunksize=len(choices))):
        data[list(choices)[i%len(choices)]].append(record)
    stats={k:report(z) for k,z in data.items()}
    for k,v in stats.items():print(k,v,flush=True)
    winner=max([k for k in choices if k!='decoder'],key=lambda k:stats[k]['rank'])
    save('selection',dict(chosen=winner,summary=stats,rows=data))
    save('final',actor(choices[winner]))
    print('selected',winner,flush=True)
if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    with ProcessPoolExecutor(8) as pool:
        for s in SEEDS:train(pool,s)
        select(pool)
