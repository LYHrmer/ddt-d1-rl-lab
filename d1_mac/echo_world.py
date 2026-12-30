"""Learn delayed 50 Hz sensor transitions. The actor never gets a world/return label."""
from .echo_collect import CACHE
from .echo_data import save,read,ROOT
import numpy as np
import os,sys
import torch
from torch import nn

# Measured speed error, pitch and roll with angular velocity, bilateral
# encoder averages and wheel speeds. The actual command enters after the FIFO.
MEASURE=[1,2,3,4,5,*range(12,22)]
D=len(MEASURE)
A=slice(59,65)
H=8

def load(split):
    meta=read('collect_'+split)
    with np.load(CACHE/(split+'.npz')) as f:
        data=[f[k] for k in f.files]
    assert all(len(x)==m['ticks'] and x.shape[1]==69 for x,m in zip(data,meta,strict=True))
    return data,meta

class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=nn.Sequential(nn.Linear(2*D+13,96),nn.SiLU(),nn.Linear(96,96),
                                 nn.SiLU(),nn.Linear(96,D+1))
    def forward(self,s0,s1,u0,u1,goal):
        pred=self.model(torch.cat([s1,s1-s0,u0,u1,goal],-1))
        # Bounded observation domain. Energy is an output, never an observation.
        return torch.clamp(s1+pred[...,:D],-1.6,1.6),pred[...,D]

def windows(xs):
    indices=[];offset=0
    for x in xs:
        ix=np.flatnonzero((x[2:-H,65]>0)&(x[1:-H-1,65]>0)&(x[:-H-2,65]>0))+2
        ix=ix[x[ix+H-1,65]>0]
        indices.append(ix+offset)
        offset+=len(x)
    x=np.concatenate(xs)
    return (torch.from_numpy(x[:,MEASURE].copy()),torch.from_numpy(x[:,A].copy()),
        torch.from_numpy(x[:,0:1].copy()),torch.from_numpy(np.sqrt(np.maximum(0,np.diff(x[:,68])))/2.5),
        torch.from_numpy(np.concatenate(indices)))

def train(xs):
    torch.manual_seed(380129)
    net=World()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    obs,commands,speed,cost,ix=windows(xs)
    history=[]
    scale=obs[ix].std(0).clamp_min(.14)
    for epoch in range(27):
        h=1 if epoch<4 else 3 if epoch<9 else H
        if epoch in (14,22):
            for g in opt.param_groups:g['lr']*=.4
        stats=[]
        for i in ix[torch.randperm(len(ix))].split(512):
            a,b=obs[i-1],obs[i]
            loss=0.
            for j in range(h):
                t=i+j
                a,(b,e)=b,net(a,b,commands[t-2],commands[t-1],speed[t])
                err=(b-obs[t+1])/scale
                loss=loss+(err.square().mean()+.20*(e-cost[t]).square().mean())/(1.+j*.2)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            stats.append(loss.item())
        history.append(float(np.mean(stats)))
        if epoch%3==2:print('fit',epoch+1,h,history[-1],len(ix),flush=True)
    save('world',dict(layers=[p.detach().tolist() for p in net.parameters()],
        scale=scale.tolist(),windows=len(ix),loss=history,horizon=H))
    return net,scale

def frozen():
    w=read('world')
    net=World()
    with torch.no_grad():
        for p,t in zip(net.parameters(),w['layers'],strict=True):p.copy_(torch.tensor(t))
    net.requires_grad_(False)
    return net

@torch.no_grad()
def audit(net,scale,data,meta):
    matches=[];exclude=[]
    for i in range(0,len(data),2):
        a,b=data[i:i+2]
        n=min(len(a),len(b))
        diff=np.flatnonzero(np.max(abs(a[:n,A]-b[:n,A]),axis=1)>1.e-6)
        if not len(diff) or diff[0]+H>=n:
            exclude.append(meta[i]['name']);continue
        t=diff[0]
        if not np.array_equal(a[t-1:t+1,:44],b[t-1:t+1,:44]):
            exclude.append(meta[i]['name']);continue
        matches.extend([x[t-2:t+H+1] for x in (a,b)])
    x=torch.tensor(np.array(matches))
    a,b=x[:,1,MEASURE],x[:,2,MEASURE]
    report={}
    for t in range(2,2+H):
        a,(b,e)=b,net(a,b,x[:,t-2,A],x[:,t-1,A],x[:,t,:1])
        if t-1 not in (2,3,4,5,6,8):continue
        y=x[:,t+1,MEASURE]
        actual=(y[::2]-y[1::2])/scale
        predicted=(b[::2]-b[1::2])/scale
        n=torch.linalg.norm(actual)
        report[str(20*(t-1))]=dict(rel=float(torch.linalg.norm(predicted-actual)/n),
            cosine=float((predicted*actual).sum()/(n*torch.linalg.norm(predicted))),
            rms=float(torch.sqrt((((b-y)/scale)**2).mean())),aligned=int(((predicted*actual).sum(1)>0).sum()))
    save('world_check',dict(pairs=len(matches)//2,exclude=exclude,horizons=report))
    print('check',len(matches)//2,report,flush=True)

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    torch.set_num_threads(1)
    if 'fit' in sys.argv:train(load('identify')[0])
    if 'check' in sys.argv:audit(frozen(),torch.tensor(read('world')['scale']),*load('validate'))
