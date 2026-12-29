"""On-policy recurrent clipped policy gradients on full physical routes.

Common random numbers pair the exploration draws. Rewards and state histories
are separated: the network only receives x and its own previous hidden state.
"""
import os,sys,time,hashlib
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
from .cedar_course import courses
from .cedar_trial import run
from .cedar_data import read,save,ROOT
from .cedar_value import NX,NH,NY,DECAY,weights
from .span_stop import stopped,sustain

SEED=14316377
EXPLORE=np.array([.112,.135,.16,.105,.105,.14,.155,.17,.17,.095,.10,.115,.21,.19,.15])
GAMMA=dict(policy=.999,short=.88,rule=.999)


def rollout(spec):
    scene,actor,seed,sign,sigma,stop=spec
    stream=np.random.default_rng(seed)
    xs=[];ys=[];plant=[]
    def capture(s,a,first):
        if first:
            plant.extend([s,a])
            if sign:
                a.noise=lambda tick:sign*stream.normal(size=NY)*sigma
                a.collect=lambda x,y:(xs.append(x),ys.append(y))
    r=run(scene,actor,'learn',capture)
    s,a=plant
    if sign:a.collect=a.noise=None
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
    brief.update(ticks=len(x),trajectory=hashlib.sha256(x.tobytes()+y.tobytes()+cash.tobytes()).hexdigest())
    return brief,x,y,cash


def key(records):
    return [sum(v['ok'] for v in records),-sum(v['danger'] for v in records),
            float(np.mean([v['score'] for v in records]))]


def start(kind):
    import torch as t
    from torch import nn
    t.set_num_threads(1)
    t.manual_seed(SEED)
    init=read('init')
    a,b,c=[nn.Parameter(t.tensor(v,dtype=t.float32)) for v in init['model']]
    # Tune a conventional fixed linear controller as a capacity control.
    mask=t.zeros_like(c)
    mask[:,:NX]=(c[:,:NX]!=0).float()
    mask[:,0]=1.
    if kind=='rule':
        a.requires_grad_(False)
        b.requires_grad_(False)
        c.register_hook(lambda g:g*mask)
    value=nn.Sequential(nn.Linear(NX+NH,48),nn.Tanh(),nn.Linear(48,1))
    actor_opt=t.optim.Adam([a,b,c],lr=.00065 if kind!='rule' else .0018)
    critic_opt=t.optim.Adam(value.parameters(),lr=.006)
    def pack():
        return dict(init,model=[v.detach().numpy().tolist() for v in (a,b,c)])
    return (a,b,c),value,actor_opt,critic_opt,pack


def optimize(state,runs,sigma,gamma):
    import torch as t
    model,value,actor_opt,critic_opt,pack=state
    a,b,c=model
    n=len(runs);length=max(map(lambda r:len(r[1]),runs))
    pad=lambda d:t.tensor(np.stack([np.pad(v[d],((0,length-len(v[d])),(0,0))) for v in runs]))
    x=pad(1);y=pad(2)
    valid=t.arange(length)[None,:]<t.tensor([len(r[1]) for r in runs])[:,None]
    ret=np.zeros((n,length),np.float32)
    for j,(_,_,_,cash) in enumerate(runs):
        g=0.
        for i in reversed(range(len(cash))):
            g=float(cash[i])+gamma*g
            ret[j,i]=g
    R=t.tensor(ret)
    std=t.tensor(sigma,dtype=t.float32)
    decay=t.tensor(DECAY,dtype=t.float32)
    def unroll():
        # Exact recurrent backpropagation across the episode including each
        # landing. Empty suffixes are masked; no hidden-state resets at bars.
        inp=(x@a.T).transpose(0,1).unbind()
        h=t.zeros(n,NH);hist=[]
        for z in inp:
            h=h+decay*((z+h@b.T).tanh()-h)
            hist.append(h)
        return t.cat([x,t.stack(hist,1)],-1)
    with t.no_grad():
        old=unroll()
        data=old[valid]
        mu=data@c.T
        actions=y[valid]
        norm=((actions-mu)/std).square().sum(1)
        # A baseline formed from the current sensory state only. No scene
        # identifier, true pose, contact or future trail enters the critic.
        baseline=value(data).squeeze(1)
        advantage=R[valid]-baseline
        advantage=(advantage-advantage.mean())/(advantage.std()+1e-5)
    history=[]
    for _ in range(4):
        z=unroll()[valid]
        sq=((actions-z@c.T)/std).square().sum(1)
        ratio=(.5*(norm-sq)).clamp(-8,8).exp()
        loss=-t.minimum(ratio*advantage,ratio.clamp(.82,1.18)*advantage).mean()
        kl=float(((ratio-1)-ratio.log()).mean().detach())
        if kl>.035:break
        actor_opt.zero_grad()
        loss.backward()
        grad=t.nn.utils.clip_grad_norm_(model,.65)
        actor_opt.step()
        history.append([float(loss.detach()),float(grad),kl])
    for _ in range(5):
        error=(value(data).squeeze(1)-R[valid]).square().mean()
        critic_opt.zero_grad();error.backward()
        t.nn.utils.clip_grad_norm_(value.parameters(),5.)
        critic_opt.step()
    return dict(ticks=int(valid.sum()),updates=history,valueMSE=float(error.detach()),
                avgReturn=float(R[:,0].mean()),noiseRMS=float((norm.mean()/NY).sqrt()))


def schedule():
    rng=np.random.default_rng(SEED)
    def shuffled(k,m):
        g=list(courses(k))
        return [[g[i] for i in block] for block in rng.permutation(len(g)).reshape(-1,m)]
    for fast,stop in zip(shuffled('train',16),shuffled('stop_train',4),strict=True):
        yield [(s,False,int(rng.integers(2**31))) for s in fast]+[(s,True,int(rng.integers(2**31))) for s in stop]
    for group in shuffled('route',16):
        yield [(s,False,int(rng.integers(2**31))) for s in group]


def scale(epoch):
    return EXPLORE*(1. if epoch<=24 else .65)


def train(pool,kinds):
    assert not (ROOT/'lock.json').exists()
    states={k:start(k) for k in kinds}
    log={k:[] for k in kinds}
    t0=time.time()
    for epoch,group in enumerate(schedule(),1):
        params={k:v[-1]() for k,v in states.items()}
        jobs=[(r,params[k],seed,p,scale(epoch),brake) for r,brake,seed in group
              for k in states for p in (1,-1)]
        result=list(pool.map(rollout,jobs,chunksize=2))
        for ix,(kind,state) in enumerate(states.items()):
            batch=[trial for j,trial in enumerate(result) if j//2%len(states)==ix]
            for same,opp in zip(batch[::2],batch[1::2],strict=True):
                assert same[0]['name']==opp[0]['name'] and np.array_equal(same[1][0],opp[1][0])
            stats=optimize(state,batch,scale(epoch),GAMMA[kind])
            info=[r[0] for r in batch]
            score=key(info)
            log[kind].append(dict(epoch=epoch,key=score,trials=info,stats=stats,net=state[-1]()))
            print(kind,epoch,score[:2],round(stats['noiseRMS'],4),stats['ticks'],round(time.time()-t0),flush=True)
            if epoch%4==0:save('train_'+kind,log[kind])


def dev(pool):
    assert not (ROOT/'lock.json').exists()
    epochs=[8,16,24,32,40]
    keys=list(GAMMA)
    nets={(k,i):read('train_'+k)[i-1]['net'] for k in keys for i in epochs}
    rows=[(r,False) for r in courses('dev')]+[(r,True) for r in courses('stop_dev')]
    records={k:[] for k in nets}
    for n,(s,b) in enumerate(rows):
        if n%8==0:
            chunk=rows[n:n+8]
            results=pool.map(rollout,[(r,w,0,0,None,flag) for r,flag in chunk for w in nets.values()],chunksize=3)
            for _ in chunk:
                for k in nets:records[k].append(next(results))
            print('dev',n+len(chunk),flush=True)
    selection={}
    for k in keys:
        choices=[dict(epoch=e,records=records[k,e],key=key(records[k,e]),
                      cross=key(records[k,e][:64]),stop=key(records[k,e][64:])) for e in epochs]
        v=max(choices,key=lambda d:d['key'])
        selection[k]=dict(best=v['epoch'],candidates=choices)
        save('actor' if k=='policy' else k,nets[k,v['epoch']])
        print(k,v['epoch'],[(z['cross'][0],z['stop'][0],z['key'][1]) for z in choices],flush=True)
    save('selection',selection)


if __name__=='__main__':
    with ProcessPoolExecutor(int(os.environ.get('D1_CEDAR_WORKERS','8'))) as pool:
        if 'dev' in sys.argv:dev(pool)
        else:train(pool,sys.argv[1:] or list(GAMMA))
