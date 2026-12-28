"""Fit a shared option head from measured crossing returns and non-rail expert proposals."""
import numpy as np
import torch
from torch import nn
from .jump_choice_train import ROOT as JUMP,load,reward,CENTRE,SCALE
from .sense_estimator import ROOT
from .select_phase import save

OPTIONS=('roll','stairs','jump','avoid')


def train():
    torch.set_num_threads(1)
    torch.manual_seed(72894)
    rng=np.random.default_rng(72894)
    groups=load([JUMP/'options.jsonl'])
    obs=np.array([g[0]['obs'] for g in groups])
    values=np.array([[reward(r) for r in g] for g in groups])
    policy=nn.Sequential(nn.Linear(10,32),nn.Tanh(),nn.Linear(32,24),nn.Tanh(),nn.Linear(24,4))
    optimizer=torch.optim.AdamW(policy.parameters(),lr=.007)
    # Crossing rollouts measure all four options from an identical initial state.
    # Use fitted option regret plus classification of the best observed return.
    for _ in range(600):
        idx=rng.integers(len(obs),size=256)
        jitter=rng.normal(size=(len(idx),6))*[.0015,.004,.065,.06,.09,0.]
        a=(obs[idx]+jitter-CENTRE)/SCALE
        rails=np.c_[a,np.ones(len(idx)),np.zeros((len(idx),3))]
        # Distil motion proposals that have no isolated, measurable hurdle.
        # Lateral/turn intent overrides the relief channel while avoiding.
        terrain,wall,turn=rng.integers(2,size=(3,192))
        plain=np.c_[np.zeros((len(terrain),7)),terrain,wall,turn]
        route=np.where(wall|turn,3,terrain)
        logit=policy(torch.tensor(np.vstack([rails,plain]),dtype=torch.float32))
        q=torch.tensor(values[idx],dtype=torch.float32)
        label=torch.tensor(np.r_[values[idx].argmax(1),route])
        regret=(logit[:len(idx)].softmax(-1)*(q.amax(1,keepdim=True)-q)).sum(1)
        loss=nn.functional.cross_entropy(logit,label)+regret.mean()*.15
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x=np.c_[(obs-CENTRE)/SCALE,np.ones(len(obs)),np.zeros((len(obs),3))]
    pred=policy(torch.tensor(x,dtype=torch.float32)).argmax(1).numpy()
    save(ROOT/'router.json',dict(options=OPTIONS,centre=CENTRE.tolist(),scale=SCALE.tolist(),
         groups=len(obs),seed=72894,matched=int((pred==values.argmax(1)).sum()),
         layers=[[l.weight.tolist(),l.bias.tolist()] for l in policy if isinstance(l,nn.Linear)]))
    print('in-sample',len(obs),int((pred==values.argmax(1)).sum()),np.bincount(pred))


if __name__=='__main__':
    train()
