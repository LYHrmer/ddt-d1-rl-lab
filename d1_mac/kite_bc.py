"""Teacher command distillation, without state-machine or phase labels."""
import sys
import numpy as np
import torch
from torch import nn
from .kite_collect import CACHE
from .kite_data import save
from .vista_data import read as old

class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(22,64,batch_first=True)
        self.out=nn.Sequential(nn.Linear(64+22,64),nn.Tanh(),nn.Linear(64,7))
    def forward(self,x):
        return self.out(torch.cat([self.gru(x)[0],x],dim=-1))

def sequences(keys):
    seq=[]
    for key in keys:
        z=np.load(CACHE/(key+'.npz'))
        seq.extend(np.split(z['data'],np.cumsum(z['lens'])[:-1]))
    n=len(seq)
    # Failure prefixes remain in the corpus. Truncate only the padding budget.
    data=np.zeros((n,88,30),np.float32)
    for i,s in enumerate(seq):
        k=min(len(s),88)
        data[i,:k,:29]=s[:k]
        data[i,:k,29]=1.
        if s[k-1,-1]:
            data[i,k:k+5]=data[i,k-1]
    return torch.tensor(data[:,:np.max(np.count_nonzero(data[:,:,29],axis=1))])

def train(keys,steps,tag):
    torch.manual_seed(71367)
    torch.set_num_threads(1)
    model=Body()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    ds=sequences(keys)
    print(ds.shape,flush=True)
    inherited=old('actor')
    losses=[]
    for i in range(1,steps+1):
        if i==steps*4//5:opt.param_groups[0]['lr']=.0007
        v=ds[torch.randint(len(ds),(48,))]
        x=v[:,:,:22]
        out=model(x+torch.randn_like(x)*.016)
        err=(out[:,:,:6]-v[:,:,22:28]).square().mean(2)
        end=nn.functional.binary_cross_entropy_with_logits(out[:,:,6],v[:,:,28],reduction='none')
        loss=((err+.023*end)*v[:,:,29]).sum()/v[:,:,29].sum()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),.6)
        opt.step()
        if i%200==0 or i==steps:
            losses.append([i,float(loss.detach())])
            print(tag,*losses[-1],flush=True)
        if i%1000==0 or i==steps:
            net=dict(body=[p.detach().tolist() for p in model.parameters()],
                     stop=inherited['heads']['stop'],reach=inherited['reach'],
                     adjust=np.zeros((6,65)).tolist(),route=np.zeros((4,10)).tolist(),
                     losses=losses,samples=len(ds))
            save(tag,net)
if __name__=='__main__':train(sys.argv[3:],int(sys.argv[2]),sys.argv[1])
