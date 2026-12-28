"""Two-decision offline Monte Carlo control from paired whole-route branches."""
import json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .select_phase import save
from .tack_policy import ACTIONS,ROOT,initial,encode,envelope,bids,utility
from .tack_data import generate

N=len(ACTIONS)


def branch_rows(part,partial=False):
    if part not in ('train','dev'):
        raise ValueError(part)
    with (ROOT/(part+'.jsonl')).open() as a,(ROOT/('extra_'+part+'.jsonl')).open() as b:
        for row,la,lb in zip(generate(part),a,b,strict=not partial):
            x,y=json.loads(la),json.loads(lb)
            assert row==x['scene']==y['scene']
            assert len(x['runs'])==12 and len(y['runs'])==2
            runs=[r for i in (0,1) for r in [*x['runs'][i*6:(i+1)*6],y['runs'][i]]]
            yield row,runs


def samples(part,partial=False):
    batch=[]
    for row,runs in branch_rows(part,partial):
        k=row['decision']
        events=[r['events'][k] for r in runs]
        ref=events[0]
        assert all(all(e[t]==ref[t] for t in ('obs','pre','t','x','joules','joint')) for e in events)
        if not ref['joint']:
            assert all(r==runs[0] for r in runs)
            continue
        first=[initial(ref['obs'],ref['pre'],i) for i in range(2)]
        mid=[events[i*N]['z'] for i in range(2)]
        for j,e in enumerate(events):
            assert e['a']==3+j//N and e['k']==j%N and e['z']==mid[j//N]
            assert e['mid']==events[j//N*N]['mid']
        ok=np.array([r['passed'] for r in runs])
        cost=np.zeros(2*N)
        if ok.any():
            for name,scale in [('joules',320.),('t',16.)]:
                val=np.array([r['end'][name] for r in runs])
                cost[ok]+=(val[ok]-val[ok].min())/scale
        batch.append((first,mid,ok,cost))
    return batch


def train(rows,stage):
    inputs=[[[encode(item[stage][i],k,stage==1) for k in range(N)] for i in (0,1)] for item in rows]
    x=torch.tensor(inputs,dtype=torch.float32).flatten(1,2)
    y,c=[torch.tensor(np.stack([r[i] for r in rows]),dtype=torch.float32) for i in (2,3)]
    m=dict(w=[],b=[],out=[],bias=[])
    for seed in range(930,941):
        torch.manual_seed(seed+400*stage)
        idx=torch.randperm(len(rows))[:int(.88*len(rows))]
        net=nn.Sequential(nn.Linear(x.size(-1),20),nn.Tanh(),nn.Linear(20,2))
        opt=torch.optim.AdamW(net.parameters(),lr=.016,weight_decay=.12)
        for j in range(200):
            q,z=net(x[idx]).unbind(-1)
            loss=nn.functional.binary_cross_entropy_with_logits(q,y[idx])
            loss+=.65*nn.functional.smooth_l1_loss(z*y[idx],c[idx].clamp_max(2))
            opt.zero_grad()
            loss.backward()
            opt.step()
        for key,val in zip(m,net.parameters(),strict=True):
            m[key].append(val.detach().tolist())
    return m


def grade(data,ids):
    return [sum(int(r[2][j]) for r,j in zip(data,ids,strict=True)),
            -sum(float(r[3][j]) for r,j in zip(data,ids,strict=True))]


def select(scores):
    side=scores[:,0].max(-1).argmax(-1)
    return side*N+scores[np.arange(len(side)),1,side].argmax(-1)


def calibrate(rows):
    # Evaluate each controller sequentially, re-observing on the selected side.
    a,g,v,b,_=np.array(ACTIONS).T
    base=np.array([[first,mid] for first,mid,_,_ in rows])
    offset=base[:,:,:,4,None]
    best=None
    n=0
    for rate,lead,radius in product((.135,.16,.18,.21),(-.05,0.,.035,.07,.105),(-.04,0.,.035)):
        margin=np.array([[[[min(envelope(z,k,rate,lead,radius)) for k in range(N)]
                          for z in obs] for obs in item] for item in base])
        for cap,slow,bias,turn,width in product((.02,.09,.22),(.04,.19,.42),(0.,.4,1.),(-.13,.08,.27),(-.5,.6)):
            ids=select(np.minimum(cap,margin)+slow*(v+.6*b)-bias*offset-turn*g-width*a)
            value=grade(rows,ids)
            n+=1
            if best is None or value>best[0]:
                best=(value,[rate,lead,radius,cap,slow,bias,turn,width])
    return best,n


def predict(rows,net):
    return np.array([[[bids(z,j==1,net) for z in obs] for j,obs in enumerate(r[:2])] for r in rows]).transpose(3,0,1,2,4)


def main():
    torch.set_num_threads(1)
    data=samples('train')
    dev=samples('dev')
    (grade_rule,rule),grid=calibrate(data)
    constant=max(range(N),key=lambda k:grade(data*2,[k]*len(data)+[N+k]*len(data)))
    print('samples',len(data),len(dev),'rule',grade_rule,grid,rule,'fixed',constant,flush=True)
    net=dict(version='tack-1',actions=ACTIONS,first=train(data,0),mid=train(data,1),rule=rule,grid=grid,constant=constant)
    outcomes=[]
    predictions=[predict(batch,net) for batch in (data,dev)]
    for param in product((0.,.5,1.,1.75,2.5),(.01,.035,.08,.14,.23)):
        plans=[select(utility(p,param,'tack')) for p in predictions]
        outcomes.append(dict(params=param,train=grade(data,plans[0]),dev=grade(dev,plans[1])))
    choice=max(outcomes,key=lambda r:(r['dev'][0],r['train'][0],r['dev'][1],r['train'][1]))
    net.update(params=choice['params'],selection=outcomes)
    for sample,pred in zip((data,dev),predictions):
        ids=select(utility(pred,net['params'],'tack'))
        print(len(sample),'reachable',sum(item[2].any() for item in sample),'chosen',grade(sample,ids),np.bincount(ids%N,minlength=N))
    print(choice)
    save(ROOT/'policy.json',net)


if __name__=='__main__':
    main()
