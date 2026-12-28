"""Paired Monte Carlo policy improvement from full-physics option returns."""
from itertools import product
import json
import numpy as np
import torch
from torch import nn
from .reef_policy import ROOT,PROFILES,inputs,gate,predict,plan
from .reef_data import generate
from .select_phase import save


def samples(split):
    if split not in ('train','dev'):
        raise ValueError(split)
    rows=[json.loads(s) for s in (ROOT/(split+'.jsonl')).read_text().splitlines()]
    assert [g['scene'] for g in rows]==list(generate(split))
    items=[]
    for g in rows:
        k=g['scene']['decision']
        events=[r['events'][k] for r in g['runs']]
        e=events[0]
        state=(e['obs'],e['sweep'],e['wall'])
        assert len(events)==16
        assert all((v['obs'],v['sweep'],v['wall'])==state and
                   (v['a']-3)*8+v['profile']==i for i,v in enumerate(events))
        ok=np.array([r['passed'] for r in g['runs']])
        cost=np.zeros(16)
        if ok.any():
            for name,scale in [('joules',300.),('t',12.)]:
                values=np.array([r['end'][name] for r in g['runs']])
                cost[ok]+=(values[ok]-values[ok].min())/scale
        items.append((state,ok,cost))
    return items


def train(batch):
    torch.set_num_threads(1)
    states,ok,cost=zip(*batch)
    x=torch.tensor([[inputs(*s,j//8,j%8) for j in range(16)] for s in states],dtype=torch.float32)
    y=torch.tensor(np.array(ok),dtype=torch.float32)
    z=torch.tensor(np.array(cost),dtype=torch.float32)
    ensemble=dict(w=[],b=[],out=[],bias=[])
    for seed in range(1020,1029):
        torch.manual_seed(seed)
        # Subsample whole scenario blocks, never isolated actions.
        idx=torch.randperm(len(batch))[:int(.9*len(batch))]
        net=nn.Sequential(nn.Linear(x.shape[-1],20),nn.Tanh(),nn.Linear(20,2))
        optimizer=torch.optim.AdamW(net.parameters(),lr=.018,weight_decay=.08)
        for t in range(165):
            score,power=net(x[idx]).unbind(-1)
            loss=nn.functional.binary_cross_entropy_with_logits(score,y[idx])
            loss+=.75*nn.functional.smooth_l1_loss(power*y[idx],z[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        for name,p in zip(ensemble,net.parameters()):
            ensemble[name].append(p.detach().tolist())
    return ensemble


def grade(batch,actions):
    return (sum(int(ok[j]) for (_,ok,_),j in zip(batch,actions,strict=True)),
            -sum(cost[j] for (_,_,cost),j in zip(batch,actions,strict=True)))


def calibrate(batch):
    # Exhaustive same-action geometric control. Train-only optimization.
    states=[s for s,_,_ in batch]
    offset=np.array([[s[0][4]*(1-2*(j//8)) for j in range(16)] for s in states])
    x,y=np.array([[[s[2][2*(j//8)]-gate(s[0],s[1],j%8),
                      s[2][2*(j//8)+1]-s[0][2]/2] for j in range(16)] for s in states]).transpose(2,0,1)
    a,g,v=np.array(PROFILES*2).T
    best=None
    n=0
    for speed,lead in product((.13,.16,.18,.21),(-.06,0.,.05,.1,.14)):
        m=np.minimum.reduce([y-a-rad+np.maximum(x-dist-lead,0)*speed/v
                             for dist,rad in ((.43,.07),(.29,.22),(.16,.255))])
        for limit,bias,slow,wide,delay in product((.025,.08,.16,.3),(0.,.35,1.),
                           (.02,.06,.12,.24),(-.015,.02,.09),(-.01,.02,.08)):
            par=[speed,lead,limit,bias,slow,wide,delay]
            scores=np.minimum(m,limit)-bias*offset-slow*(v<.1)-wide*(a>.4)-delay*(g>.5)
            result=grade(batch,scores.argmax(axis=1))
            if best is None or result>best[0]:
                best=(result,par)
            n+=1
    return best[1],n


def main():
    batch=samples('train')
    model=train(batch)
    rule,n=calibrate(batch)
    # Favor the best fixed setting across both forced sides.
    pairs=[(s,y[i:i+8],z[i:i+8]) for s,y,z in batch for i in (0,8)]
    constant=max(range(8),key=lambda k:grade(pairs,[k]*len(pairs)))
    dev=samples('dev')
    results=[]
    def scores(rows):
        return [predict(*s,model) for s,_,_ in rows]
    dv,tr=scores(dev),scores(batch)
    for risk,weight in product((.25,.75,1.25,1.75),(.015,.03,.06,.10,.16)):
        def check(rows,pred):
            indices=[int(np.argmax(p-risk*d-weight*c)) for p,d,c in pred]
            return grade(rows,indices)
        results.append(dict(choice=[risk,weight],dev=check(dev,dv),train=check(batch,tr)))
    choice=max(results,key=lambda r:(r['dev'],r['train']))['choice']
    net=dict(version='reef-1',profiles=PROFILES,choice=choice,model=model,rule=rule,
             grid=n,constant=constant,selection=results)
    for subset in (batch,dev):
        print('oracle',sum(y.any() for _,y,_ in subset),'of',len(subset))
        for variant in ('reef','rule','safety','amplitude','gate','speed'):
            actions=[plan(*s,variant,net) for s,_,_ in subset]
            print(variant,grade(subset,[(a-3)*8+k for a,k in actions]),np.bincount([k for a,k in actions],minlength=8))
    print('selected',choice,rule,n,constant)
    save(ROOT/'policy.json',net)


if __name__=='__main__':
    main()
