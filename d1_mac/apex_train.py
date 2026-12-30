"""Fit a multi-head Monte Carlo action-value ensemble from paired D1 interventions."""
from .apex_data import read,save,ROOT
from .apex_collect import ACTIONS
from .kite_data import read as previous
import numpy as np

def targets(row):
    g=row['runs']
    passed=[r['energy'] for r in g if r['fast']]
    center=np.mean(passed) if passed else 0.
    data=[];masks=[]
    for r in g:
        f,b,fc,bc=r['gap']
        struck=any(i==row['j'] and name.startswith('F') for i,name in r['contacts'])
        # A front strike terminates observation. No reward for unobserved rear space.
        front=min(f,fc);rear=min(b,bc)
        margin=np.clip(min(front,rear)/.045,-.3,1.) if r['over'] else -.3
        risk=r['state'] in ('fallen','collision','unstopped')
        energy=np.clip((r['energy']-center)/35.,-1.,1.) if r['fast'] else 0.
        reward=(1.65*r['fast']+1.6*r['over']-.8*risk+1.25*margin
                +.28*(np.clip(rear/.06,0.,1.) if r['over'] else 0.)
                -.15*energy-.14*min(1.,r['recovery']*18.)-.3*(r['state']=='fallen'))
        delay=(r['flight'][0]-r['decision'][0]*10-160)/25 if r['flight'] else 0.
        data.append([reward,np.clip(front/.05,-.25,2.),np.clip(rear/.05,-.25,2.),
                     float(r['fast']),margin,energy,delay])
        masks.append([1,1,int(not struck),1,1,int(r['fast']),int(bool(r['flight']))])
    a=np.array(data)
    a[:,0]-=a[:,0].mean()
    return a,masks

def fit(batch):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=[r for r in batch if r['state']]
    F=np.array([r['state'][1] for r in rows])
    mu=F.mean(0);scale=1./np.maximum(.012,F.std(0))
    y,mask=zip(*(targets(r) for r in rows))
    X,Y,M=[torch.tensor(np.array(v),dtype=torch.float32) for v in
           (np.clip((F-mu)*scale,-3,3),y,mask)]
    heads=[];losses=[]
    for j in range(6):
        torch.manual_seed(51237+j)
        net=nn.Sequential(nn.Linear(19,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,49))
        opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.04)
        errors=[]
        # Weights are shared by every intervention on the same state.
        weights=.3+torch.rand((len(X),1,1))*1.4
        for k in range(165):
            obs=X+torch.randn_like(X)*.045
            out=net(obs).reshape_as(Y)
            aux=torch.nn.functional.smooth_l1_loss(out,Y,beta=.28,reduction="none")
            # Supervise within-state differences, including the return-to-go.
            d=out-Y
            rel=d-d.mean(1,keepdim=True)
            loss=((aux*M*torch.tensor([1.,1.4,1.4,.6,1.,.25,.32])+ .35*rel[:,:,:1].square())*weights).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if k in (0,39,79,119,164):errors.append(float(loss.detach()))
        with torch.no_grad():
            losses.append(errors)
            heads.append([t.detach().tolist() for t in net.parameters()])
    return dict(base=previous('actor'),actions=ACTIONS,center=mu.tolist(),scale=scale.tolist(),heads=heads),dict(
        examples=len(rows),trials=len(batch)*len(ACTIONS),loss=losses,
        successes=[sum(r['runs'][i]['fast'] for r in batch) for i in range(len(ACTIONS))])

if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    branches=read('branches')
    assert len(branches)==384
    net,log=fit(branches)
    save('critic',net)
    save('training',log)
    print(log,flush=True)
