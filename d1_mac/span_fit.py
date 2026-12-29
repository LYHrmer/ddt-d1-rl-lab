"""Fitted action values, masked future proprioception and paired movement contrasts."""
import numpy as np
from .span_data import read,save,ROOT
from .span_value import BINARY,SCALE,CENTER

SEEDS=(44743,70837,1021981,1550009)


def labels(r,stage):
    hit=r['contacts']
    i=1 if stage=='next' else 0
    first=r['speeds'][0] is not None and r['speeds'][0]>=1.8 and not any(k==0 for k,part in hit)
    done=r['state']=='finish'
    crossed=done or (r['actions']>=2 and i==0)
    calf=any(k==i and part in ('RL_calf','RR_calf') for k,part in hit)
    gap=0. if calf else min(.20,max(0.,r['gaps'][i][3])) if crossed else np.nan
    return [float(r['fast']),float(bool(r['brake'] and r['brake']['safe'])),float(r['state']=='collision'),
            float(r['state']=='fallen'),float(bool(hit and hit[0][0]>=r['actions'])),
            float(gap<.020) if np.isfinite(gap) else np.nan,r['end']['joules'] if done else np.nan,
            r['peak'],gap,float(first),float(r['actions']>=2)]


def array(name):
    rows=read(name)
    paths=np.load(ROOT/(name+'.npz'))['paths']
    ready=[i for i,r in enumerate(rows) if 'runs' in r]
    x=np.array([rows[i]['x'] for i in ready])
    y=np.array([[labels(r,rows[i]['anchor']) for r in rows[i]['runs']] for i in ready])
    return x,np.concatenate([y,paths[ready].reshape(len(ready),7,-1)],axis=-1)


def learn(x,y,seed):
    import torch as t
    from torch import nn
    t.set_num_threads(1)
    t.manual_seed(seed)
    rng=np.random.default_rng(seed)
    mu,std=x.mean(axis=0),x.std(axis=0).clip(.004)
    obs=t.tensor(np.clip((x-mu)/std,-3.,3.),dtype=t.float32)
    target=t.tensor((y-CENTER)/SCALE,dtype=t.float32)
    mask=t.isfinite(target).float()
    target=target.nan_to_num()
    # The shared decoder maps each action embedding to a sensor sequence.
    net=nn.Sequential(nn.Linear(x.shape[1],72),nn.Tanh(),nn.Linear(72,56),nn.Tanh(),
                      nn.Linear(56,7*32),nn.Tanh(),nn.Unflatten(1,(7,32)),nn.Linear(32,len(SCALE)))
    opt=t.optim.AdamW(net.parameters(),lr=.0038,weight_decay=.016)
    log=[]
    for epoch in range(76):
        if epoch in (38,60):opt.param_groups[0]['lr']*=.38
        costs=[]
        for ids in np.array_split(rng.permutation(len(x)),8):
            opt.zero_grad()
            u=obs[ids]
            q=net(u+.035*t.randn_like(u))
            z,m=target[ids],mask[ids]
            residual=q-z
            pair=abs(residual[:,1:]-residual[:,:1])*m[:,:1]*m[:,1:]
            err=nn.functional.smooth_l1_loss(q,z,beta=.4,reduction='none')*m
            cls=nn.functional.binary_cross_entropy_with_logits(q[:,:,BINARY],z[:,:,BINARY],reduction='none')
            loss=(.90*(cls*m[:,:,BINARY]).mean()+.28*cls[:,:,0].mean()+
                  .5*err[:,:,6:9].mean()+.68*pair[:,:,6:9].mean()+
                  1.35*err[:,:,11:].mean()+.42*pair[:,:,11:].mean())
            loss.backward()
            opt.step()
            costs.append(float(loss.detach()))
        if epoch%5==0:log.append(float(np.mean(costs)))
    layers=[]
    for i in (0,2,4,7):
        layers.append([v.detach().numpy().astype(float).round(8).tolist() for v in net[i].parameters()])
    return dict(seed=seed,mu=mu.tolist(),std=std.tolist(),layers=layers,loss=log)


if __name__=='__main__':
    assert not (ROOT/'lock.json').exists()
    x,y=array('train')
    assert x.shape[1]==87
    models=[]
    for seed in SEEDS:
        model=learn(x,y,seed)
        models.append(model)
        print(x.shape,y.shape,seed,model['loss'][-1],flush=True)
    save('net',dict(models=models))
