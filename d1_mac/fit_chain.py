"""Three-decision fitted Q learning and action-conditional front-impulse regression."""
import argparse
from pathlib import Path
import json
import numpy as np

from .chain_samples import jobs
from .chain_cases import prior_signatures, save, SEED
from .grip_chain import VERSION, OBS, GRID, N, PARAMS, START, validate

GAMMA=.93


def reward(row,terminal,active):
    # Dense, additive transitions. Only the last decision receives the
    # success/failure result. A terminal fall cannot earn credit for stopping early.
    r=(.85*row['distance']-.95*row['error']-2.8*row['reverse']-.14*row['peak']
       -.005*row['edge']-.008*row['rear']-.002*(row['front']+row['braking'])
       -.021*row['opposed']+.31*row['lifts'])
    if terminal:
        r+=(2.6+1.35*(active==4)) if terminal=='finish' else -4.
    return r


def transitions(episodes):
    samples=[]
    for ep in episodes:
        rows=ep['rows']
        rewards=[reward(r,ep['state'] if j==len(rows)-1 else None,ep['active'])
                 for j,r in enumerate(rows)]
        for i,r in enumerate(rows):
            stop=min(i+3,len(rows))
            target=sum(GAMMA**(j-i)*rewards[j] for j in range(i,stop))
            nxt=rows[stop]['obs'] if stop<len(rows) else r['obs']
            # Window spans up to three actual decisions, even if a recovery
            # ends and resumes. Never bootstrap from another episode.
            samples.append((r['obs'],r['action'],rewards[i],target,nxt,
                            GAMMA**3 if stop<len(rows) else 0.,
                            r['front_target'],r['complete']))
    return [np.asarray(v) for v in zip(*samples)]


def load(work,stage):
    d=json.loads((work/(stage+'.json')).read_text())
    if d['weights']!=prior_signatures():
        raise ValueError('Stale dataset')
    if stage=='refresh' and d['source']!=json.loads((work/'first.json').read_text()):
        raise ValueError('Stale on-policy trajectories')
    for ep,(c,plan,seed) in zip(d['episodes'],jobs(stage),strict=True):
        if (ep['name'],ep['plan'],ep['seed'])!=(c['name'],plan,seed):
            raise ValueError('Training schedule mismatch')
    return d['episodes']


def fit(episodes,seed,epochs=38):
    import torch
    import torch.nn as nn
    from copy import deepcopy
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x,a,now,nstep,xnext,discount,front,complete=transitions(episodes)
    center=x.mean(0)
    scale=x.std(0).clip(.025)
    def norm(v):
        return torch.tensor(np.clip((v-center)/scale,-5.,5.),dtype=torch.float32)
    def tensor(v):
        return torch.tensor(v,dtype=torch.float32)
    x,xnext=norm(x),norm(xnext)
    a=torch.tensor(a,dtype=torch.long)
    now,nstep,discount,front,complete=map(tensor,(now,nstep,discount,front,complete))
    networks=[]
    losses=[]
    for j in range(3):
        torch.manual_seed(seed+j)
        net=nn.Sequential(nn.Linear(len(OBS),64),nn.Tanh(),nn.Linear(64,48),nn.Tanh(),nn.Linear(48,3*N))
        target=deepcopy(net).eval()
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.007)
        rows=torch.arange(len(a))
        for epoch in range(epochs):
            # Double Q target. Online selects the next action, lagged weights
            # evaluate it. Both values are detached during regression.
            with torch.no_grad():
                next_choice=net(xnext)[:,:N].argmax(1)
                td=nstep+discount*target(xnext)[rows,next_choice]
            for ids in torch.randperm(len(a)).split(256):
                out=net(x[ids]).reshape(-1,3,N)
                y=out.gather(2,a[ids,None,None].expand(-1,3,1)).squeeze(-1)
                qloss=nn.functional.smooth_l1_loss(y[:,0],td[ids])
                myopic=nn.functional.smooth_l1_loss(y[:,1],now[ids])
                sensor=((y[:,2]-front[ids]/5.).square()*complete[ids]).mean()
                # Modest conservative penalty on actions absent from a state.
                conservative=(torch.logsumexp(out[:,0],1)-y[:,0]).mean()
                loss=qloss+.65*myopic+1.2*sensor+.035*conservative
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),3.)
                opt.step()
            if (epoch+1)%4==0:
                target.load_state_dict(net.state_dict())
        networks.append([[m.weight.detach().tolist(),m.bias.detach().tolist()] for m in net
                         if isinstance(m,nn.Linear)])
        with torch.no_grad():
            out=net(x).reshape(-1,3,N)
            losses.append(float((out[rows,0,a]-td).abs().mean()))
    data=dict(version=VERSION,base=prior_signatures(),nstep=3,gamma=GAMMA,period=10,
              actions=GRID.tolist(),obs=list(OBS),names=list(PARAMS),params=START.tolist(),
              center=center.tolist(),scale=scale.tolist(),nets=networks)
    return validate(data),dict(seed=seed,epochs=epochs,episodes=len(episodes),decisions=len(a),
                  bootstrapped=int((discount>0).sum()),complete=int(complete.sum()),fit_mae=losses)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('stage',choices=['first','second'])
    a=p.parse_args()
    batch=['sweep','explore']+(['refresh'] if a.stage=='second' else [])
    episodes=sum([load(a.work,k) for k in batch],[])
    print('fitting',len(episodes),flush=True)
    d,stats=fit(episodes,SEED+(220 if a.stage=='second' else 200))
    save(a.work/(a.stage+'.json'),d)
    save(a.work/(a.stage+'-stats.json'),stats)
    print(stats,flush=True)
