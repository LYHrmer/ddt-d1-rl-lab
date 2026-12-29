"""Fitted Monte Carlo action values on matched branches, including failures."""
import numpy as np
from .prism_data import read,save,ROOT
from .prism_value import OFFSET,SCALE

SEEDS=(8019,40001,112992,550123,997111)


def target(run):
    # Mask right-censored branches independently. Contacts are zero-clearance
    # terminal returns, including a contact within the model's 1 mm margin.
    g=[]
    for i,d in enumerate(run['gaps']):
        hit=any(part.startswith('FR'[i%2]) and part.endswith(('_foot','_calf')[i//2])
                for _,part in run['hits'])
        g.append(0. if hit else min(.20,max(0.,d)) if run['state']=='finish' else np.nan)
    y=[run['recovery'],run['energy']] if run['state']=='finish' else [np.nan,np.nan]
    return g+y+[float(v<.020) if np.isfinite(v) else v for v in g]+[float(not run['fast'])]+g


def learn(x,y,seed,short):
    import torch as t
    from torch import nn
    t.set_num_threads(1)
    t.manual_seed(seed)
    rng=np.random.default_rng(seed)
    mu,std=x.mean(axis=0),x.std(axis=0).clip(.035)
    obs=t.tensor(np.clip((x-mu)/std,-3.,3.),dtype=t.float32)
    if short:obs[:,29:]=0.
    labels=t.tensor((y-OFFSET)/SCALE,dtype=t.float32)
    mask=t.isfinite(labels).float()
    labels=labels.nan_to_num()
    n=y.shape[1]
    # Shared state value plus an action advantage per channel. Combine the
    # two affine maps on export so native and browser need only three layers.
    net=nn.Sequential(nn.Linear(x.shape[1],64),nn.Tanh(),nn.Linear(64,48),nn.Tanh(),nn.Linear(48,(n+1)*15))
    opt=t.optim.AdamW(net.parameters(),lr=.003,weight_decay=.008)
    def merge(q):
        return q[:,:1]+.52*q[:,1:]
    history=[]
    for epoch in range(80):
        if epoch in [42,66]:opt.param_groups[0]['lr']*=.38
        total=[]
        for ids in np.array_split(rng.permutation(len(x)),12):
            opt.zero_grad()
            X=obs[ids]
            r=merge(net(X+.04*t.randn_like(X)).view(-1,n+1,15))
            z=labels[ids]
            m=mask[ids]
            err=z-r
            reg=nn.functional.smooth_l1_loss(r[:,:,:6],z[:,:,:6],beta=.65,reduction='none')
            bce=nn.functional.binary_cross_entropy_with_logits(r[:,:,6:11],z[:,:,6:11],reduction='none')
            tail=t.maximum(.15*err[:,:,11:],-.85*err[:,:,11:])
            # Explicitly supervise differences against continuing Vault from
            # the very same history, only on jointly observed channels.
            pair=err[:,:,:6]-err[:,:1,:6]
            contrast=pair.abs()*m[:,:,:6]*m[:,:1,:6]
            loss=((reg*m[:,:,:6]).mean()+.60*contrast.mean()+
                  1.6*(bce*m[:,:,6:11]).mean()+.7*bce[:,:,4].mean()+
                  .9*(tail*m[:,:,11:]).mean())
            loss.backward()
            opt.step()
            total.append(float(loss.detach()))
        if epoch%10==9:history.append(float(np.mean(total)))
    layers=[]
    for i in (0,2,4):
        layer=[]
        for p in net[i].parameters():
            a=p.detach()
            if short and i==0 and a.ndim==2:
                a=a.clone()
                a[:,29:]=0.
            if i==4:
                a=merge(a.view(1,n+1,15,-1)).reshape(n*15,-1)
                if p.ndim==1:a=a.ravel()
            layer.append(a.numpy().astype(float).round(8).tolist())
        layers.append(layer)
    return dict(seed=seed,mu=mu.tolist(),scale=std.tolist(),layers=layers,history=history)


def rulebook(x,runs):
    # Same observed velocities and paired rollout budget. Fit a piecewise
    # constant takeoff rule vs estimated edge speed and acceleration.
    z=x[1::2]
    scores=np.array([[float(a['fast'])*12.-2.*(a['state']=='fallen')+
                      (min(min(a['gaps']),.055)*12.-a['recovery']-a['energy']/1400.
                       if a['fast'] else 0.) for a in row] for row in runs])
    fixed=int(scores.mean(axis=0).argmax())
    candidates=[]
    for acc in (-.35,0.,.25,.5,.85):
        v=z[:,4]+acc*z[:,5]
        for k in (3,5,7):
            cuts=np.quantile(v,np.arange(1,k)/k)
            groups=np.searchsorted(cuts,v)
            table=[int(scores[groups==i].sum(axis=0).argmax()) for i in range(k)]
            score=scores[np.arange(len(v)),np.array(table)[groups]].mean()
            candidates.append(dict(value=float(score),fixed=fixed,table=table,cuts=cuts.tolist(),acc=acc))
    return sorted(candidates,key=lambda r:-r['value'])


def fit():
    assert not (ROOT/'lock.json').exists()
    rows=[r for r in read('train') if 'runs' in r]
    x=np.array([x for row in rows for x in row['x']])
    assert x.shape==(len(rows)*2,40)
    runs=[r['runs'] for r in rows]
    y=np.repeat(np.array([[target(a) for a in row] for row in runs]),2,axis=0)
    save('rules',rulebook(x,runs))
    for short in (False,True):
        ensemble=[]
        for seed in SEEDS:
            m=learn(x,y,seed,short)
            ensemble.append(m)
            print('edges',not short,seed,m['history'][-1],flush=True)
        save('short' if short else 'net',dict(ensemble=ensemble))


if __name__=='__main__':fit()
