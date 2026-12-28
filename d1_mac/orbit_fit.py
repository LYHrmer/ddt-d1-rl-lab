"""Offline fitted Q iteration at option boundaries. No hand-labelled actions."""
from pathlib import Path
from itertools import product
import json
import argparse
import math
import numpy as np
from .orbit_policy import FIELDS,ACTIONS,VERSION,ROOT,values
from .select_phase import save

# The same task-space scales for all options, including evasive manoeuvres.
def reward(e):
    if not e['ok']:
        return -1.
    cost=(e['duration']/11.,e['energy']/940.,e['peak']/10.,e['speed_error']/.38)
    return 1.+sum(math.exp(-x*x) for x in cost)/len(cost)


def pick(obs,net):
    return int(values(obs,net).argmax())


def transitions(groups):
    data=[]
    for g in groups:
        for r in g['results']:
            path=r['events']
            for i,e in enumerate(path):
                # The repeated prefix is the same physical transition, count it once.
                if i<len(g['prefix']) and r is not g['results'][0]:
                    continue
                nxt=path[i+1]['obs'] if i+1<len(path) else None
                data.append((e['obs'],e['a'],float(e['ok']),reward(e),nxt))
    return data


def calibrate(groups):
    # Exhaustive threshold baseline fitted to the same 4-way returns.
    groups=[g for g in groups if all(len(r['events'])>len(g['prefix']) for r in g['results'])]
    matrix=[[r['events'][len(g['prefix'])] for r in g['results']] for g in groups]
    obs=np.array([m[0]['obs'] for m in matrix])
    scores=np.array([[reward(e) for e in m] for m in matrix])
    best=-math.inf
    for low,mid,high,long in product(np.arange(.014,.049,.002),np.arange(.052,.101,.003),
                                      np.arange(.102,.151,.003),np.arange(.04,.301,.01)):
        h,d=obs[:,0],obs[:,1]
        via=np.where((obs[:,5]==0)|(h>high)|(d>long),3,np.where(h<=low,0,np.where(h<=mid,1,2)))
        score=scores[np.arange(len(obs)),via].mean()
        if score>best:
            best=score
            limits=[float(v) for v in (low,mid,high,long)]
    return limits


def fit(data,seed=7736,discount=.55,mask=()):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    obs,action,ok,returns,nxt=zip(*data)
    # Use physical scales so small random changes to pitch, etc. do not
    # dominate geometry. Masked ablations are refitted from scratch.
    mu=np.array([.070,.069,1.35,2.35,0.,.5,.63,0.,0.,0.,470.,0.,0.,0.,.35,0.,0.,0.,0.])
    scale=np.array([.040,.065,1.2,1.1,.6,.5,.8,.22,.25,1.,530.,.8,.8,400.,1.8,3.,3.,3.,3.])
    for j in mask:
        scale[j]=1.e16
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32)
    def norm(x):
        return tensor(((np.array(x)-mu)/scale).clip(-5.,5.))
    x=norm(obs)
    next_x=norm([v if v is not None else mu for v in nxt])
    bootstrap=tensor([float(v is not None) for v in nxt])
    success=tensor(ok)
    target=tensor(returns)
    chosen=torch.tensor(action)
    rng=np.random.default_rng(seed)
    ensemble=[]
    for member in range(5):
        net=nn.Sequential(nn.Linear(len(mu),48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,8))
        opt=torch.optim.AdamW(net.parameters(),lr=.011,weight_decay=.007)
        weights=tensor(rng.uniform(.3,1.7,size=len(data)))
        q=target.clone()
        # First learn the measured option return, then add the best next
        # option value on real, uninterrupted two-decision trajectories.
        for epoch in range(425):
            if epoch in (230,325):
                with torch.no_grad():
                    logit,value=net(next_x).chunk(2,dim=-1)
                    next_val=((value+1.)*logit.sigmoid()-1.).amax(1).clip(0.,2.)
                    q=target+discount*bootstrap*next_val
                opt.param_groups[0]['lr']*=.55
            prediction=net(x+torch.randn_like(x)*.008)
            ix=torch.arange(len(x))
            logit=prediction[ix,chosen]
            estimate=prediction[ix,chosen+4]
            # Success and conditional return heads share a representation.
            # A clipped residual prevents a rare high impact dominating training.
            bce=nn.functional.binary_cross_entropy_with_logits(logit,success,reduction='none')
            cost=nn.functional.smooth_l1_loss(estimate,q,beta=.08,reduction='none')
            loss=(weights*(bce+success*cost)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        ensemble.append([[l.weight.tolist(),l.bias.tolist()] for l in net if isinstance(l,nn.Linear)])
    return dict(version=VERSION,fields=FIELDS,actions=ACTIONS,discount=discount,seed=seed,
                mean=mu.tolist(),std=scale.tolist(),ensemble=ensemble,mask=list(mask),
                transitions=len(data),links=int(bootstrap.sum()))


def run(work,initial):
    single=json.loads((work/'train.json').read_text())
    if len(single)!=240:
        raise ValueError('Incomplete train split')
    if initial:
        save(work/'initial.json',fit(transitions(single),discount=0.))
        return
    pair=json.loads((work/'pair.json').read_text())
    if len(pair)!=72:
        raise ValueError('Incomplete pair split')
    hard=json.loads((work/'hard.json').read_text())
    if len(hard)!=144:
        raise ValueError('Incomplete hard split')
    groups=single+pair+hard
    data=transitions(groups)
    ROOT.mkdir(exist_ok=True,parents=True)
    save(ROOT/'training.json',groups)
    limits=calibrate(groups)
    print('thresholds',limits,flush=True)
    for key,discount,mask in [('policy',.55,()),('short',0.,()),('blind',.55,range(6)),('base',.55,())]:
        net=fit(transitions(single+pair) if key=='base' else data,discount=discount,mask=mask)
        net.update(limits=limits)
        save(ROOT/(key+'.json'),net)
        print(key,net['transitions'],net['links'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--initial',action='store_true')
    a=p.parse_args()
    run(a.work,a.initial)
