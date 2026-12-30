"""Diagnostic only. Can an 8-step prediction bootstrap the second crossing reliably?"""
import torch
from torch import nn
import numpy as np
from .echo_world import load,frozen,MEASURE,A,H
from .echo_data import save,ROOT
from .echo_credit import hazard_score

@torch.no_grad()
def pairs(part,wm):
    data,meta=load(part)
    observed=[];credit=[];exclude=[];names=[]
    for i in range(0,len(data),2):
        a,b=data[i:i+2]
        n=min(len(a),len(b))
        diff=np.flatnonzero(np.max(abs(a[:n,A]-b[:n,A]),axis=1)>1.e-6)
        if not len(diff) or diff[0]+H>=n or not all(m['rails'][0][0] for m in meta[i:i+2]):
            exclude.append(meta[i]['name']);continue
        t=diff[0]
        if not np.array_equal(a[t-1:t+1,:44],b[t-1:t+1,:44]):
            exclude.append(meta[i]['name']);continue
        observed.extend([z[t-2:t+H+1,:65] for z in (a,b)])
        credit.append([hazard_score(meta[i+j],1) for j in (0,1)])
        names.append(meta[i]['name'])
    x=torch.tensor(np.array(observed))
    a,b=x[:,1,MEASURE],x[:,2,MEASURE]
    seq=[b]
    for j in range(2,H+2):
        a,(b,_)=b,wm(a,b,x[:,j-2,A],x[:,j-1,A],x[:,j,:1])
        seq.append(b)
    # Only the common sensory prefix and imagined proprioception. No later camera frames.
    phi=torch.cat([x[:,2,:44],*seq[2::2]],1).reshape(len(credit),2,-1)
    y=torch.tensor(credit)
    return phi,torch.tanh((y[:,0]-y[:,1])/.9),names,exclude

def fit():
    torch.manual_seed(78196)
    wm=frozen()
    train,refresh,test=[pairs(part,wm) for part in ('identify','roll','validate')]
    x,y=[torch.cat([train[i],refresh[i]]) for i in (0,1)]
    testX,testY,names,exclude=test
    scale=x.std((0,1)).clamp_min(.06)
    mu=x.mean((0,1))
    net=nn.Sequential(nn.Linear(x.shape[-1],48),nn.Tanh(),nn.Linear(48,16),nn.SiLU(),nn.Linear(16,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    def result(feat):
        v=net(((feat-mu)/scale).clamp(-4,4))
        return v[:,0,0]-v[:,1,0]
    for epoch in range(25):
        for j in torch.randperm(len(x)).split(48):
            loss=(result(x[j])-y[j]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        def stats(u,v):
            p=result(u)
            return dict(n=len(v),mae=(p-v).abs().mean(),zero=v.abs().mean(),
                correlation=torch.corrcoef(torch.stack([p,v]))[0,1],nonzero=(v!=0).sum(),correct=(v*p>0).sum())
        pred=result(testX)
        doc=dict(training=stats(x,y),validation=stats(testX,testY),excluded=exclude,
             effects=list(zip(names,testY.tolist(),pred.tolist())),parameters=[v.tolist() for v in net.parameters()],
             center=mu.tolist(),scale=scale.tolist())
        save('value_check',doc)
        print(doc['training'],doc['validation'])

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    torch.set_num_threads(1)
    fit()
