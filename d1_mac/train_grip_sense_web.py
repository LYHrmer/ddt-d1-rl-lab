"""Fit the browser's per-wheel contact observer to training-only WASM labels."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

def distill_router():
    """Combine the existing optical PPO scores and navigation/terrain proposals.

    Only leapTrain optical frames enter the cross-domain mixture. Perturb each
    frame, then pair it with held, stopped, detouring and climbing commands.
    """
    source = Path(__file__).parent/'results'/'nav_jump_rl'
    ppo = json.loads((source/'choice.js').read_text().split('=',1)[1].strip().rstrip(';'))
    frames = [r['obs'] for r in map(json.loads,(source/'options.jsonl').read_text().splitlines())
              if r['obs'] and r['challenge'].startswith('leapTrain')]
    rng = np.random.default_rng(83019)
    n = 24000
    obs = np.asarray(frames)[rng.integers(len(frames),size=n)]
    obs += rng.normal(size=obs.shape)*[.007,.012,.06,.12,.09,0]
    def layer(x, name):
        w = np.asarray(ppo[name])
        return np.einsum('bi,ji->bj',x,w[:,:-1])+w[:,-1]
    z = (obs-ppo['centre'])/ppo['scale']
    logits = layer(np.tanh(layer(z,'hidden')),'out')
    assert np.isfinite(logits).all()
    prob = np.exp(2*(logits-logits.max(1,keepdims=True)))
    prob /= prob.sum(1,keepdims=True)
    move,avoid,stairs,visible = rng.random((4,n)) < np.array([.9,.25,.42,.48])[:,None]
    support = rng.uniform(.05,1,n)
    # Distil PPO proposals, including the unsafe landing veto and low-support
    # stop examples. The four-option PPO is frozen.
    choice = logits.argmax(1)
    choice[(choice==2)&(support<.16)] = 4
    choice[obs[:,5]<.5] = 3
    y = np.where(move,np.where(avoid,3,np.where(visible,choice,stairs.astype(int))),4)
    x = np.column_stack([move,avoid,stairs,visible,support,
                         visible*obs[:,5],prob*visible[:,None]])
    x,y = torch.tensor(x,dtype=torch.float32),torch.tensor(y)
    torch.manual_seed(83019)
    net = nn.Sequential(nn.Linear(x.shape[1],20),nn.ReLU(),nn.Linear(20,5))
    opt = torch.optim.AdamW(net.parameters(),lr=.02)
    for _ in range(36):
        for ids in torch.randperm(n).split(512):
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(net(x[ids]),y[ids]).backward()
            opt.step()
    with torch.no_grad():
        accuracy = (net(x).argmax(1)==y).float().mean().item()
    layers = [dict(w=l.weight.tolist(),b=l.bias.tolist()) for l in net if isinstance(l,nn.Linear)]
    return dict(layers=layers,ppo=ppo),dict(n=n,trainAccuracy=accuracy,frames=len(frames))

def train(root):
    torch.set_num_threads(1)
    torch.manual_seed(23015)
    data = np.concatenate([np.fromfile(root/f'sensors{i}.f32', np.float32).reshape(-1, 29)
                           for i in range(3)])
    x = torch.from_numpy(data[:, :-1])
    mean, std = x.mean(0), x.std(0).clamp_min(.0001)
    x = ((x-mean)/std).clamp(-10,10)
    y = torch.from_numpy(data[:, -1]).clamp(0,800)
    model = nn.Sequential(nn.Linear(x.shape[1],48),nn.ReLU(),nn.Linear(48,32),nn.ReLU(),
                          nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.0001)
    target = y.sqrt()/10
    for epoch in range(42):
        if epoch in (24,36):
            optimizer.param_groups[0]['lr'] *= .25
        for idx in torch.randperm(len(y)).split(1024):
            estimate = model(x[idx]).flatten()
            error = nn.functional.smooth_l1_loss(estimate,target[idx],beta=.06)
            loss = error+.25*nn.functional.smooth_l1_loss(
                estimate.square(),y[idx]/100,beta=.08)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch%8==1:
            print(epoch,loss.item(),flush=True)
    with torch.no_grad():
        pred = model(x).flatten().clamp_min(0).square()*100
    weights=dict(mean=mean.tolist(),std=std.tolist(),scale=1,shift=0,
                 layers=[dict(w=l.weight.tolist(),b=l.bias.tolist()) for l in model
                         if isinstance(l,nn.Linear)])
    report=dict(samples=len(y),trainMAE=(pred-y).abs().mean().item(),
                load18=((pred>18)==(y>18)).float().mean().item())
    weights['router'],report['router'] = distill_router()
    print(report)
    (root/'training.json').write_text(json.dumps(report)+'\n')
    (root/'policy.json').write_text(json.dumps(weights,separators=(',',':'))+'\n')

if __name__ == '__main__':
    train(Path(sys.argv[1]))
