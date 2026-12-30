"""Diagnostic only. Identify short closed-loop effects of one motor pulse, without simulator state."""
from concurrent.futures import ProcessPoolExecutor
import os,sys
import numpy as np
from .apex_trial import run
from .nova_collect import Recorder,actor
from .nova_data import save,read
from .nova_course import courses
from .kite_input import SCALE

# Four measured packets, one intervention, 40 and 100 ms closed-loop outcomes.
OUT=[2,3,4,5,*range(12,22)]
H=4

class Complete(Exception):pass

class Probe(Recorder):
    def update(self,*args):
        result=super().update(*args)
        if self.at is not None and self.tick>=self.at+5:raise Complete
        return result

def pair(job):
    scene,seed=job
    rng=np.random.default_rng(seed)
    dt=int(rng.integers(3,27))
    channel=seed%6
    change=np.zeros(6)
    change[channel]=rng.uniform(.11,.25)
    samples=[]
    for sign in (1.,-1.):
        held=[]
        def capture(s,a,first):
            if not first:return
            held.append(a)
            a.at=None
            def noise(tick):
                if a.at is None and tick-a.start==dt:
                    a.at=tick
                    a.index=len(a.decisions)
                    return sign*change
                return 0.
            a.noise=noise
        try:run(scene,dict(base=actor('kite')),'kite',capture,True,Probe)
        except Complete:pass
        a=held[0]
        if a.at is None or len(a.decisions)<a.index+6:return dict(name=scene['name'],missing=True)
        x=np.array(a.decisions)
        j=a.index
        history=x[j-H+1:j+1,:44].ravel()
        action=np.array(next(e[2:] for e in a.effects if e[0]==a.at))
        labels=x[[j+2,j+5]][:,OUT]-x[j,OUT]
        samples.append((history,action,labels))
    (x,u,y),(z,v,w)=samples
    np.testing.assert_array_equal(x,z)
    np.testing.assert_allclose(u-v,2*change,atol=1.e-10,rtol=0)
    return dict(name=scene['name'],x=x.tolist(),u=u.tolist(),v=v.tolist(),
                y=y.tolist(),w=w.tolist(),channel=channel,tick=dt,speed=scene['speed'])

def clip(u,goal):
    scale=SCALE[None]
    p=np.zeros_like(u)
    p[:,2::3]=13.79*goal[:,None]+.4
    lim=np.array([.25,.4,34.]*2)
    return (np.clip(u*scale+p,-lim,lim)-p)/scale

def matrices(rows):
    x,u,v,y,w=[np.array([r[k] for r in rows if not r.get('missing')]) for k in ('x','u','v','y','w')]
    goal=x[:,-44]/4.+2.1
    return x,clip(u,goal),clip(v,goal),y.reshape(len(x),-1),w.reshape(len(x),-1)

def learn():
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(217804)
    # Predict the changes, not the absolute poses.
    X=[];U=[];Y=[]
    with np.load(os.environ['W']+'/teacher.npz') as f:
        for k in f.files:
            s=f[k]
            idx=np.nonzero(s[H-1:-5,22]>0)[0]+H-1
            if not len(idx):continue
            X.append(s[idx[:,None]+np.arange(1-H,1),:44].reshape(len(idx),-1))
            U.append(clip(s[idx+1,38:44],s[idx,0]/4.+2.1))
            Y.append(np.column_stack([s[idx+j][:,OUT]-s[idx][:,OUT] for j in (2,5)]))
    X,U,Y=map(np.concatenate,(X,U,Y))
    scale=np.maximum(Y.std(0),.03)
    def T(*args):return [torch.tensor(v,dtype=torch.float32) for v in args]
    A,B,C=T(X,U,Y/scale)
    x,u,v,y,w=matrices(read('effects_train'))
    z,f,g,l,r=T(x,u,v,y/scale,w/scale)
    net=nn.Sequential(nn.Linear(H*44,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,len(OUT)*2*7))
    def forward(x,u):
        m=net(x).reshape(len(x),-1,7)
        return m[:,:,0]+(m[:,:,1:]*u.unsqueeze(1)).sum(2)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    models={}
    import copy
    for epoch in range(28):
        if epoch==18:
            passive=copy.deepcopy(net)
            passive_opt=torch.optim.AdamW(passive.parameters(),lr=.002)
            passive_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
        for ids in torch.randperm(len(X)).split(512):
            loss=(forward(A[ids],B[ids])-C[ids]).square().mean()
            if epoch>=18:
                p=passive(A[ids]).reshape(len(ids),-1,7)
                pred=p[:,:,0]+(p[:,:,1:]*B[ids].unsqueeze(1)).sum(2)
                control_loss=(pred-C[ids]).square().mean()
                passive_opt.zero_grad()
                control_loss.backward()
                passive_opt.step()
                # Supervise changes within exactly shared histories, both signs.
                take=torch.randperm(len(z))[:64]
                a,b=forward(z[take],f[take]),forward(z[take],g[take])
                diff=(a-b)-(l[take]-r[take])
                loss=loss+1.4*diff.square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch in (17,27):models[epoch]=[p.detach().tolist() for p in net.parameters()]
    models['passive28']=[p.detach().tolist() for p in passive.parameters()]
    save('effect_models',dict(scale=scale.tolist(),models=models,passive=len(X),pairs=len(x)))
    report={};test=read('effects_check')
    x,u,v,y,w=matrices(test)
    dx,du,dv=T(x,u,v)
    for epoch,weights in models.items():
        with torch.no_grad():
            for p,b in zip(net.parameters(),weights):p.copy_(torch.tensor(b))
            a=forward(dx,du).numpy()*scale
            b=forward(dx,dv).numpy()*scale
        out={}
        for j,delay in enumerate(('40ms','100ms')):
            ix=slice(14*j,14*(j+1))
            e=((a-b)/scale)[:,ix]
            d=((y-w)/scale)[:,ix]
            valid=np.linalg.norm(d,axis=1)>.001
            out[delay]=dict(n=len(x),nonzero=int(valid.sum()),sameCommand=int(np.sum(np.linalg.norm(u-v,axis=1)<1.e-8)),
                relativeRMSE=float(np.linalg.norm(e-d)/np.linalg.norm(d)),
                predictionRMSE=float(np.sqrt(np.mean((((a-y)/scale)[:,ix])**2))),
                aligned=int(np.sum((e*d).sum(1)[valid]>0.)),cosine=float((e*d).sum()/(np.linalg.norm(e)*np.linalg.norm(d))))
        report[epoch]=out
    save('effects',report)
    print(report)

if __name__=='__main__':
    if 'sample' in sys.argv:
        with ProcessPoolExecutor(3) as pool:
            for split,n,key,seed in [('route',144,'effects_train',846072),('identify',60,'effects_check',990054)]:
                rows=list(pool.map(pair,zip(courses(split),range(seed,seed+n))))
                save(key,rows)
                print(key,len(rows),sum(r.get('missing',False) for r in rows),flush=True)
    if 'fit' in sys.argv:learn()
