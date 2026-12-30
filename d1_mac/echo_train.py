"""Paired return learning across jumps and local BPTT through a frozen sensor model."""
import numpy as np
import torch
from torch import nn
from .echo_world import load,frozen,MEASURE
from .echo_data import read,save,ROOT
from .echo_credit import credit,masks
from .echo_action import AMPLITUDE
import time,sys,os

SEED=361477
STEPS=(5,12,22,34)

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(44,16,batch_first=True)
        # Trainable long-memory bias. No reset on crossing, landing or a new observation.
        with torch.no_grad():
            self.gru.bias_ih_l0[16:32].copy_(torch.linspace(1.8,4.7,16))
        self.head=nn.Sequential(nn.Linear(60,32),nn.Tanh(),nn.Linear(32,9),nn.Tanh())
        with torch.no_grad():
            self.head[2].weight.mul_(.12)
            self.head[2].bias.zero_()
    def forward(self,x,start=None):
        sequence,_=self.gru(x,start)
        return self.head(torch.cat([x,sequence],-1)),sequence

def export(net):return [w.detach().tolist() for w in net.parameters()]

def pack(keys):
    tapes=[]
    for key in keys:
        data,rows=load(key)
        first=key in ('identify','roll')
        paired=0
        for i in range(0,len(data),2):
            assert rows[i]['name']==rows[i+1]['name'] and rows[i]['sign']==1 and rows[i+1]['sign']==-1
            full,second=credit(rows,[i,i+1],first)
            local,_=credit(rows,[i,i+1],first,True)
            paired+=int(second!=0.)
            for j,sign in [(i,1),(i+1,-1)]:
                x=data[j]
                w,r=masks(x,full)
                _,stop=masks(x,local)
                # Only for measuring the isolated second-rail path into the first jump.
                _,future=masks(x,np.array([np.tanh(second/.9)]))
                tapes.append(np.column_stack([x,w,sign*r,sign*stop,sign*future]))
        print('prepared',key,len(data),paired,flush=True)
    # Pad at the right. Zero loss weights exclude all padding from the objective.
    sizes=np.array(list(map(len,tapes)))
    array=np.zeros((len(tapes),int(sizes.max()),81),np.float32)
    for i,x in enumerate(tapes):array[i,:len(x)]=x
    return torch.from_numpy(array),sizes

def goals(x):
    mid=13.79*(x[:,0:1]/4+2.1)+.4
    steer=mid*x.new_tensor([0,0,1,0,0,1])
    width=x.new_tensor([.25,.40,34.]*2)
    scale=x.new_tensor([.22,.36,10.]*2)
    return (-width-steer)/scale,(width-steer)/scale

def imagine(net,wm,z,hidden,horizon,generator):
    # Open-loop recorded nominal commands and exogenous optical features.
    # The residual controller, its GRU and delayed proprioception are rolled forward.
    valid=z[:,:,65].unfold(1,horizon+2,1).amin(2)>0
    ids=torch.nonzero(valid)
    if not len(ids):return hidden.sum()*0.
    b,i=ids[torch.randint(len(ids),(256,),generator=generator)].T
    t=i+2
    h=hidden[b,t-1].unsqueeze(0)
    sun=z[b,t-1][:,MEASURE]
    state=z[b,t][:,MEASURE]
    u0,u1=z[b,t-2,59:65],z[b,t-1,59:65]
    lo,hi=goals(z[b,t])
    loss=0.
    amp=z.new_tensor(AMPLITUDE)
    for j in range(horizon):
        row=z[b,t+j]
        packet=row[:,:44].clone()
        packet[:,MEASURE]=state
        packet[:,38:44]=u1.clamp(-1.6,1.6)
        control,next_h=net(packet.unsqueeze(1),h)
        h=next_h.transpose(0,1)
        v=control[:,0]
        p=row[:,44:50]
        target=p+amp*v[:,2:8]+.32*v[:,8:]*(u1-p)
        target=torch.maximum(lo,torch.minimum(hi,target))
        pred,e=wm(sun,state,u0,u1,packet[:,:1])
        # Real second-jump returns supply the long horizon separately. The
        # local dynamics objective penalizes energy, tilt and unsupported drift.
        if j:
            tracking=(pred-z[b,t+j+1][:,MEASURE]).square().mean()
            loss=loss+.98**j*(e.square().mean()+.6*pred[:,1:5].square().mean()+1.5*tracking)
        sun,state=state,pred
        u0,u1=u1,target
    return loss/(horizon-1)

def measure(net,wm,batch):
    # A gradient path test, with exactly the same sensor histories. Isolate
    # real second-rail score differences on paired first-jump interventions.
    z=batch[:192]
    p,h=net(z[:,:,:44])
    first=z[:,:,69:78]
    score=z[:,:,80:81]
    advantage=-(p*score*first*z[:,:,50:59]).sum()/len(z)
    modeled=imagine(net,wm,z,h,8,torch.Generator().manual_seed(382))
    def grad(loss):
        g=torch.autograd.grad(loss,[*net.parameters(),p],retain_graph=True,allow_unused=True)
        def norm(items):return float(sum(s.square().sum() for s in items if s is not None).sqrt())
        return dict(core=norm(g[:4]),head=norm(g[4:8]))
    derivative=torch.autograd.grad(advantage,p,retain_graph=True)[0]
    return dict(rail2=grad(advantage),world=grad(modeled),firstMotor=float(derivative[:,:,2:8].norm()),
        activeSamples=int((derivative[:,:,2:8].abs().sum(2)>0).sum()))

def segment_forward(net,z):
    """Identical forward values, but no gradient across a motor release."""
    x=z[:,:,:44]
    with torch.no_grad():history=net.gru(x)[0]
    B,T,_=x.shape
    start=torch.ones(B,T,dtype=torch.bool)
    start[:,1:]=(z[:,:-1,22]>0)&(z[:,:-1,65]==0)
    b,t=start.nonzero().T
    flat=b*T+t
    length=torch.diff(flat,append=flat.new_tensor([B*T]))
    offsets=torch.arange(int(length.max()))
    keep=offsets[None,:]<length[:,None]
    cols=(t[:,None]+offsets).clamp_max(T-1)
    rows=b[:,None].expand_as(cols)
    h0=history[b,(t-1).clamp_min(0)]*(t>0)[:,None]
    states=net.gru(x[rows,cols],h0[None].contiguous())[0]
    h=torch.zeros_like(history)
    h[rows[keep],cols[keep]]=states[keep]
    return net.head(torch.cat([x,h],-1)),h

def fit(tag,keys,count,checks):
    torch.manual_seed(SEED)
    net=Actor()
    start=[w.detach().clone() for w in net.gru.parameters()]
    wm=frozen()
    tape,sizes=pack(keys)
    generator=torch.Generator().manual_seed(76576)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.005)
    init=measure(net,wm,tape)
    log=[];now=time.monotonic()
    cut=tag=='local'
    for epoch in range(1,count+1):
        if epoch==19:
            for g in opt.param_groups:g['lr']*=.55
        stats=[]
        pairs=torch.randperm(len(tape)//2)
        for ids in pairs.split(48):
            i=torch.stack([2*ids,2*ids+1],1).flatten()
            n=int(sizes[i.numpy()].max())
            z=tape[i,:n]
            p,h=segment_forward(net,z) if cut else net(z[:,:,:44])
            # Conservative paired advantage regression. Use a common mask and
            # paired outcome difference, not the reward of either branch alone.
            weights=z[:,:,69:78]
            returns=z[:,:,79 if cut else 78].unsqueeze(2)
            delta=z[:,:,50:59]
            primary=((p.square() - 5.*returns*delta*p)*weights).sum()/len(i)
            model=imagine(net,wm,z,h,8,generator) if tag!='unmodeled' else p.sum()*0.
            loss=primary+.085*model
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),.45)
            opt.step()
            stats.append([primary.item(),model.item(),p.detach().abs().mean().item()])
        row=dict(epoch=epoch,loss=np.mean(stats,0).tolist(),
                 recurrentChange=float(sum((w.detach()-s).square().sum() for w,s in zip(net.gru.parameters(),start)).sqrt()))
        if epoch in checks:
            save(tag+str(epoch),export(net))
            print(tag,epoch,row,round(time.monotonic()-now,1),flush=True)
        log.append(row)
    save('training_'+tag,dict(seed=SEED,initial=init,final=measure(net,wm,tape),history=log,keys=keys))

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    torch.set_num_threads(1)
    for tag in sys.argv[1:]:
        if tag=='pilot':fit(tag,['identify'],12,(5,12))
        elif tag in ('full','local','unmodeled'):fit(tag,['identify','train','roll'],max(STEPS),STEPS)
        else:raise ValueError(tag)
