"""On-policy recurrent clipped policy gradients on full physical routes.

Common random numbers pair the exploration draws. Rewards and state histories
are separated: the network only receives x and its own previous hidden state.
"""
import os,sys,time,hashlib
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
from .vista_course import courses
from .vista_trial import run
from .vista_data import read,save,ROOT
from .cedar_train import optimize
from .cedar_value import NX,NH,NY,DECAY,weights
from .span_stop import stopped,sustain

SEED=47001321
EXPLORE=np.array([.18,.078,.21,.075,.075,.09,.09,.12,.12,.072,.065,.059,.01,.15,.12])
from functools import lru_cache


@lru_cache(None)
def parent():
    return read('spatial')



def rollout(spec):
    scene,actor,seed,sign,sigma,stop=spec
    stream=np.random.default_rng(seed)
    xs=[];ys=[];plant=[]
    def capture(s,a,first):
        if first:
            plant.extend([s,a])
            if sign:
                a.noise=lambda tick:sign*stream.normal(size=NY)*sigma
                a.record=lambda x,y:(xs.append(x),ys.append(y))
    r=run(scene,dict(parent(),free=actor),'learn',capture)
    s,a=plant
    if sign:a.record=a.noise=None
    hold=sustain(s,a,r) if stop else {}
    good=stopped(dict(scene=scene,runs={'a':r},holds={'a':hold}),'a',len(scene['sequence'])>1) if stop else r['fast']
    n=len(r['rails'])
    hazard=r['state'] in ('collision','fallen','unstopped') or hold.get('state') in ('moved','collision','fallen')
    missed=bool(r['contacts'] and r['contacts'][0][0]>=len(r['actions']))
    gap=min(v['gap'] for v in r['rails'])
    speed=sum(v['speed'] is not None and v['speed']>=1.8 for v in r['rails'])
    # Terminal score applies to the whole route. A safe abort is never a
    # crossing. Only stop scenes reward remaining still over a full six seconds.
    R=10.*good-6.*hazard-2.5*missed-2.5*(r['state']=='fallen')
    R+=1.2*speed+22*min(.05,gap)-2.*r['peak']-3.*r['recovery']
    if stop:R+=min(1.5,hold.get('minGap',0.))-.001*r['end']['joules']
    elif good:R+=(890.-r['end']['joules']/n)/105.
    brief=dict(name=scene['name'],stop=stop,ok=bool(good),danger=hazard,miss=missed,state=r['state'],
        reason=r['reason'],gap=gap,speed=speed,peak=r['peak'],contacts=r['contacts'],J=r['end']['joules'],
        hold=hold,flips=r['usage']['flips'],active=r['usage']['active'],slow=r['usage']['slow'],
        score=float(R),seed=seed,sign=sign)
    if not sign:return brief
    x=np.asarray(xs,dtype=np.float32)
    y=np.asarray(ys,dtype=np.float32)
    # Local postural shaping, plus delayed whole-course outcome. Shift one
    # control interval back to account for the command queue.
    cash=-.007*(x[:,10]**2+.5*x[:,11]**2+.65*x[:,12]**2+.35*x[:,14]**2)
    cash-=.0015*np.maximum(0.,x[:,9]**2-.08)
    for j,e in enumerate(r['actions']):
        i=max(0,min(len(cash)-1,round(e['t']/.02)+34))
        if j<n:
            v=r['rails'][j]
            if v['speed'] is not None:cash[i]+=1.2*min(.05,v['gap'])*10+float(v['speed']>=1.8)
    cash[max(0,len(cash)-2)]+=R
    brief.update(cadence=len(a.rhythm),early=sum(t[1]=='jump' and t[2]>0 for t in a.choices),ticks=len(x),trajectory=hashlib.sha256(x.tobytes()+y.tobytes()+cash.tobytes()).hexdigest())
    return brief,x,y,cash


def start():
    import torch as t
    from torch import nn
    t.set_num_threads(1)
    t.manual_seed(SEED)
    a,b,c=[np.array(v) for v in parent()['motor']['model']]
    # Warm start from the fitted motor. New spatial channels and new
    # cadence/launch heads must learn their own effects from exploration.
    a[:,[29,30,31,32,33,35]]=0.
    c[:,[29,30,31,32,33,35]]=0.
    c[[0,1,2,11,12]]=0.
    c[11,0]=-.105
    c[1,0]=.035
    c[3:11]*=.23
    model=[nn.Parameter(t.tensor(v,dtype=t.float32)) for v in (a,b,c)]
    value=nn.Sequential(nn.Linear(NX+NH,48),nn.Tanh(),nn.Linear(48,1))
    actor_opt=t.optim.Adam(model,lr=.00048)
    critic_opt=t.optim.Adam(value.parameters(),lr=.006)
    def pack():return dict(model=[v.detach().numpy().tolist() for v in model])
    return model,value,actor_opt,critic_opt,pack


def train(pool):
    rng=np.random.default_rng(SEED)
    state=start()
    net=state[-1]()
    save('warm',net)
    groups=list(courses('route'))[80:]+list(courses('train'))[:160]
    stops=list(courses('stop_train'))
    rng.shuffle(groups);rng.shuffle(stops)
    log=[];t0=time.monotonic()
    for j in range(24):
        tasks=[(s,False) for s in groups[14*j:14*j+14]]+[(s,True) for s in stops[2*j:2*j+2]]
        sigma=EXPLORE*(1. if j<12 else .65)
        jobs=[]
        for s,stop in tasks:
            seed=int(rng.integers(2**31))
            jobs.extend([(s,net,seed,sign,sigma,stop) for sign in (1,-1)])
        batch=list(pool.map(rollout,jobs))
        for u,v in zip(batch[::2],batch[1::2],strict=True):
            assert u[0]['name']==v[0]['name'] and np.array_equal(u[1][0],v[1][0])
        info=[r[0] for r in batch]
        scores=optimize(state,batch,sigma,.999)
        net=state[-1]()
        log.append(dict(epoch=j+1,trials=info,stats=scores,net=net))
        save('ppo',log)
        print(j+1,scores['ticks'],sum(r['ok'] for r in info),sum(r['danger'] for r in info),
              sum(r['early'] for r in info),round(time.monotonic()-t0),flush=True)


def validate(pool):
    from .vista_select import selection
    trials=read('ppo')
    candidates={0:read('warm'),**{k:trials[k-1]['net'] for k in (8,16,24)}}
    scores={}
    rows=[(k,s) for k in ['dev','stop_dev'] for s in courses(k)]
    for k,n in candidates.items():
        jobs=[(s,n,0,0,None,t=='stop_dev') for t,s in rows]
        runs=[dict(r,kind=t,energy=r['J']) for (t,s),r in zip(rows,pool.map(rollout,jobs),strict=True)]
        scores[k]=dict(selection(runs),runs=runs)
        print('dev',k,selection(runs),flush=True)
    common=set.intersection(*[{r['name'] for r in g['runs'] if r['ok'] and not r['stop']} for g in scores.values()])
    for g in scores.values():
        g['commonJ']=float(np.mean([r['J'] for r in g['runs'] if r['name'] in common]))
    # The untrained initialization is a control, not a selectable checkpoint.
    winner=max((8,16,24),key=lambda k:(scores[k]['score'],scores[k]['brake'],-scores[k]['commonJ']))
    save('ppo_dev',scores)
    save('continuous',dict(parent(),free=candidates[winner],epoch=winner))
    print('selected',winner,flush=True)


if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed study')
    with ProcessPoolExecutor(int(os.getenv('D1_VISTA_WORKERS','8'))) as pool:
        if 'train' in sys.argv[1:]:
            save('spatial',read('actor'))
            train(pool)
        if 'dev' in sys.argv[1:]:validate(pool)
