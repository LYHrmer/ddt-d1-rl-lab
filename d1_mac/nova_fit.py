"""Pretrain a streaming GRU by full-route BPTT on measured training histories."""
import numpy as np
import os
from .nova_data import read,save
from .nova_input import boundary
from .kite_eval import actor

def fit():
    import torch
    import torch.nn as nn
    torch.set_num_threads(1)
    torch.manual_seed(246780)
    rows=read('teacher')
    with np.load(os.environ['W']+'/teacher.npz') as file:
        xs=[file[k] for k in file.files]
    assert len(xs)==len(rows)==384
    # The teacher's unthresholded approach distance is a warm start, not an input.
    data=np.concatenate(xs)
    mask=np.isfinite(data[:,45])&(data[:,24]>0)
    f=np.asarray([boundary(x[44],x) for x in data[mask]])
    target=data[mask,45]
    weights=np.linalg.solve(f.T@f+.0001*np.eye(f.shape[1]),f.T@target)
    error=f@weights-target
    # Infer the recovery region in the learned, sensed intercept coordinate
    # from successful exits. Overlong teacher episodes also get positive labels.
    released=np.concatenate([x[x[:,47]==1] for x,r in zip(xs,rows) if r['fast']])
    distances=released[:,9]
    cut=float(np.quantile(distances,.32))
    print('samples',len(data),'distance',np.quantile(distances,[0,.1,.32,.5,.9,1]),'approach mm',np.mean(abs(error))*1000,flush=True)
    n=len(rows)
    seq=np.zeros((n,max(map(len,xs)),44),np.float32)
    y=np.zeros((*seq.shape[:2],9),np.float32)
    w=np.zeros_like(y)
    for i,x in enumerate(xs):
        size=len(x)
        seq[i,:size]=x[:,:44]
        active=x[:,22]>0
        end=((x[:,9]<=cut)|(x[:,47]>0))&active
        y[i,:size,0]=end
        w[i,:size,0]=active*(1.+(x[:,9]<-.25)*2.+end*8.)
        # Auxiliary prediction of independent legs, wheels and next visual acquisition.
        y[i,:size-1,1:7]=x[1:,38:44]
        w[i,:size-1,1:7]=(active[:-1,None]+.06)
        y[i,:size-6,7:]=x[6:,[24,26]]
        w[i,:size-6,7:]=.16
    X,Y,W=map(torch.from_numpy,(seq,y,w))
    gru=nn.GRU(44,24,batch_first=True)
    head=nn.Linear(24,9)
    opt=torch.optim.AdamW([*gru.parameters(),*head.parameters()],lr=.008)
    losses=[]
    for epoch in range(22):
        epoch_loss=0.
        for j in torch.randperm(n).split(64):
            t=max(len(xs[int(i)]) for i in j)
            out=head(gru(X[j,:t])[0])
            a,b=Y[j,:t],W[j,:t]
            loss1=nn.functional.binary_cross_entropy_with_logits(out[:,:,0],a[:,:,0],weight=b[:,:,0],reduction='sum')/b[:,:,0].sum()
            loss2=((out[:,:,1:]-a[:,:,1:]).square()*b[:,:,1:]).sum()/b[:,:,1:].sum()
            loss=loss1+.6*loss2
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gru.parameters(),1.)
            opt.step()
            epoch_loss+=loss.item()
        losses.append(epoch_loss/6.)
        if epoch%4==1:print(epoch,losses[-1],flush=True)
    save('warm',dict(base=actor('kite'),boundary=weights.tolist(),
        encoder=[p.detach().numpy().tolist() for p in gru.parameters()],
        terminal=[head.weight[0].tolist(),head.bias[0].item()]))
    save('fit',dict(rows=n,ticks=len(data),exits=len(released),cut=cut,mae=float(np.mean(abs(error))),
        losses=losses,positive=int(y[:,:,0].sum()),aux=[head.weight[1:].tolist(),head.bias[1:].tolist()]))

if __name__=='__main__':fit()
