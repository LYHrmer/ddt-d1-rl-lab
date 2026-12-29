"""Offline matched-return learning. Missing labels and pair differences are masked."""
import numpy as np
from .lever_value import CENTER,SCALE,BINARY,estimate,unpack
from .lever_data import read,save,ROOT

SEEDS=(443073,543157,823183,923923,1309571)
CONTINUOUS=[0,1,2,3,7,13,14,15]
# Units per one standard contrast: metres, recovery, joules, seconds, m/s.
DELTA=[.028,.025,.023,.08,12.,.06,.035,.028]


def labels(r,tick):
    hit=r['contacts']
    def clearance(j,col):
        part=('F','R','F','R')[col]
        kind='foot' if col<2 else 'calf'
        if any(k==j and p[0]==part and p.endswith(kind) for k,p in hit):return 0.
        if r['state']=='finish' or len(r['actions'])>j+1:
            return float(np.clip(r['gaps'][j][col],0,.20))
        return np.nan
    front,rear,calf=[clearance(0,i) for i in (0,1,3)]
    def low(v):return float(v<.02) if np.isfinite(v) else np.nan
    launch=len(r['actions'])>=2
    if launch:
        t,speed=r['actions'][1]
        t-=(tick-1)*.02
    else:t=speed=np.nan
    energy=r['energy'] if r['state']=='finish' else np.nan
    recovery=np.nan
    # Identical 600–960 ms sensor window relative to the intervention.
    # An early termination cannot be credited for a shorter recovery.
    if len(r['feedback'])>=8:
        roll,pitch,gx,gy,v=np.asarray(r['feedback'][4:8]).T[:5]
        recovery=float(np.mean(abs(roll)+abs(pitch)+.10*(abs(gx)+abs(gy))+.12*abs(v-r['actions'][0][1])))
    return np.array([front,rear,calf,recovery,float(launch),float(r['fast']),
        float(r['state'] in ('collision','fallen','unstopped')),energy,low(rear),low(calf),
        np.nan,rear,calf,t,speed,clearance(1,1),float(bool(hit and hit[0][0]>=len(r['actions'])))])


def brake_label(r):
    return [float(r['fast']),float(bool(r['brake'] and r['brake']['safe'])),
            float(r['state'] in ('collision','fallen','unstopped'))]


def array(key):
    rows=[r for r in read(key) if 'runs' in r]
    x=np.array([r['x'] for r in rows])
    y=np.array([[brake_label(a) if key=='halt' else labels(a,r['tick'])
                 for a in r['runs']] for r in rows])
    return x,y


def learn(x,y,seed,kind):
    import torch as t
    from torch import nn
    from torch.nn.functional import smooth_l1_loss as huber,binary_cross_entropy_with_logits as logloss
    t.set_num_threads(1)
    t.manual_seed(seed)
    rng=np.random.default_rng(seed)
    brake=kind=='halt'
    paired=kind=='paired'
    mu,std=x.mean(axis=0),x.std(axis=0).clip(.003)
    u=t.tensor(np.clip((x-mu)/std,-3.,3.),dtype=t.float32)
    # Approach examples are scarce. Limit both learners to the same
    # recent count of optical size exceedances, preventing near/far
    # and kinematic shortcuts across repeated approach decisions.
    if brake:
        keep=t.arange(x.shape[1])==15
        u[:,~keep]=0.
    raw=y.copy()
    if not brake:
        # The action-independent energy has no value to a ranking decision.
        e=raw[:,:,7]
        mean=np.nansum(e,axis=1)/np.maximum(1,np.isfinite(e).sum(axis=1))
        e-=mean[:,None]
        raw=(raw-CENTER)/SCALE
    target=t.tensor(raw,dtype=t.float32)
    mask=target.isfinite().float()
    target=target.nan_to_num()
    width=24 if brake else 72
    net=nn.Sequential(nn.Linear(x.shape[1],width),nn.Tanh(),nn.Linear(width,width//2),nn.Tanh(),
                      nn.Linear(width//2,int(np.prod(y.shape[1:]))))
    opt=t.optim.AdamW(net.parameters(),lr=.004,weight_decay=.026)
    log=[]
    mult=t.tensor(SCALE[CONTINUOUS]/DELTA,dtype=t.float32)
    for epoch in range(92 if not brake else 68):
        if epoch in (48,74):opt.param_groups[0]['lr']*=.4
        losses=[]
        for ids in np.array_split(rng.permutation(len(x)),8):
            opt.zero_grad()
            noise=.04*t.randn_like(u[ids])
            if brake:noise[:,~keep]=0.
            z=net(u[ids]+noise).reshape(-1,*y.shape[1:])
            v,m=target[ids],mask[ids]
            if brake:
                loss=logloss(z,v)
            else:
                if paired:z=t.cat((z[:,:1],z[:,:1]+z[:,1:]),1)
                cont=z[:,:,CONTINUOUS]
                label=v[:,:,CONTINUOUS]
                valid=m[:,:,CONTINUOUS]
                binary=z[:,:,BINARY]
                gap_error=v[:,:,11:13]-z[:,:,11:13]
                loss=(huber(cont,label,reduction='none',beta=.32)*valid).mean()
                loss+=1.1*(logloss(binary,v[:,:,BINARY],reduction='none')*m[:,:,BINARY]).mean()
                loss+=.75*((.15*gap_error+t.relu(-gap_error))*m[:,:,11:13]).mean()
                if paired:
                    # All valid pairings provide direct supervision, including
                    # pairs for which action zero had an unobservable landing.
                    d=(cont-label)*mult
                    err=d[:,:,None,:]-d[:,None,:,:]
                    both=valid[:,:,None,:]*valid[:,None,:,:]
                    loss+=.72*((t.sqrt(err.square()+.09)-.3)*both).mean()
                    # Compare odds only where two actions changed a binary outcome.
                    sign=v[:,:,None,BINARY]-v[:,None,:,BINARY]
                    change=binary[:,:,None,:]-binary[:,None,:,:]
                    ok=m[:,:,None,BINARY]*m[:,None,:,BINARY]*abs(sign)
                    loss+=.26*(nn.functional.softplus(-sign*change)*ok).sum()/ok.sum().clamp_min(8.)
            loss.backward()
            t.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            losses.append(float(loss.detach()))
        if epoch%5==0 or epoch==91:log.append(float(np.mean(losses)))
    if brake:
        with t.no_grad():net[0].weight[:,~keep]=0.
    layers=[[p.detach().numpy().astype(float).round(8).tolist() for p in net[j].parameters()] for j in (0,2,4)]
    return dict(mu=mu.tolist(),std=std.tolist(),seed=seed,layers=layers,loss=log)


def calibration(models,x,y,direct):
    p=np.array([estimate(models,a,direct=direct) for a in x])
    errors=p[:,:,11:13]-y[:,:,11:13]
    result=[]
    for e in errors.transpose(2,0,1):
        # Equal mass for each context, then equal per valid action.
        valid=np.isfinite(e)
        v=e[valid]
        w=np.broadcast_to(1./np.maximum(1,valid.sum(axis=1))[:,None],e.shape)[valid]
        idx=v.argsort()
        q=v[idx[np.searchsorted(np.cumsum(w[idx]),.85*w.sum())]]
        result.append(dict(n=int(valid.sum()),contexts=int(valid.any(axis=1).sum()),offset=max(0.,float(q))))
    return result


def fit():
    x,y=array('train')
    u,v=array('halt')
    c,g=array('cal')
    assert x.shape[1]==72 and u.shape[1]==20
    for name,a in [('load',y),('brake',v)]:print(name,a.shape,np.round(np.nanmean(a,axis=0),4),flush=True)
    stops=[learn(u,v,s,'halt') for s in SEEDS]
    # One offset template per action from common observed outcomes.
    template=np.zeros((7,17))
    for k in range(7):
        for j in range(17):
            if j==10:continue
            delta=y[:,k,j]-y[:,0,j]
            if np.isfinite(delta).any():template[k,j]=np.nanmean(delta)
    stats={}
    for kind in ('paired','direct'):
        models=[]
        for seed in SEEDS:
            m=learn(x,y,seed,kind)
            models.append(m)
            print(kind,seed,m['loss'][-1],flush=True)
        net=dict(models=models,brakes=stops,template=template.tolist())
        stats[kind]=calibration(unpack(net)[0],c,g,kind=='direct')
        print(kind,stats[kind],flush=True)
        net['reserve']=[v['offset'] for v in stats[kind]]
        save(kind,net)
    save('calibration',stats)


if __name__=='__main__':
    assert not (ROOT/'lock.json').exists()
    fit()
