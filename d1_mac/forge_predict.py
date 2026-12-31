"""Measured rollouts for a direct six-output motor decoder and two local response models."""
import numpy as np
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from .forge_data import ROOT,save,read
from .forge_course import courses
from .forge_policy import Forge,features,approach
from .nova_trial import run

@lru_cache(None)
def first():return read('first')

class Excitation(Forge):
    def decide(self,x,v,yaw,up):
        super().decide(x,v,yaw,up)
        if x[31]<1.6 or self.events:
            self.drive=float(np.clip(self.drive+self.offset,-1.8,1.8))
    def update(self,*args):
        cmd=super().update(*args)
        if not self.events and self.stage=='cruise' and not self.reason:
            cmd[0][2::3]=np.clip(cmd[0][2::3]+self.drive,-34,34)
        return cmd

def gather(job):
    scene,offset=job
    motion=[];observations=[];brake=[];start=[]
    def motor(a,u,base,p):
        motion.append(np.r_[features(a,a.raw,p,a.z),a.intent,u])
    def trace(s,a,init):
        if init:
            a.observe_motor=motor
            a.offset=offset
        else:
            x=a.raw
            observations.append([*approach(a,x),a.drive,int(a.start is None and not a.reason),int(x[31]<1.6 or bool(a.events))])
            if a.reason:
                if not start:start.extend([a.position,approach(a,x)])
                if a.braking==100:
                    brake.append([*start[1],a.position-start[0]])
    r=run(scene,first(),'forge',trace,True,Excitation)
    samples=[]
    obs=np.asarray(observations)
    for j in range(len(obs)-8):
        if obs[j,-1] and obs[j:j+9,-2].all():
            samples.append([*obs[j,:-3],np.mean(obs[j:j+8,-3]),*obs[j+8,2:5]])
    return motion,samples,brake,dict(name=scene['name'],offset=offset,outcome=r['state'],
            hits=r['contacts'],fast=r['fast'],motion=len(motion),drive=len(samples),stop=len(brake))

def ridge(x,y,penalty):
    gram=np.einsum('ni,nj->ij',x,x,optimize=False)
    rhs=np.einsum('ni,nj->ij',x,y,optimize=False)
    return np.linalg.solve(gram+np.eye(len(gram))*penalty,rhs).T

def rmse(x):return np.sqrt((x**2).mean(0)).tolist()

def fit():
    # Every member of each pair stays on the same side of the split.
    stop=list(courses('stop_train'))
    def batch(pool,source,brake):
        jobs=[(s,t) for s in source for t in (-.86,.86)]+[(s,0.) for s in brake]
        z=[[],[],[]];log=[]
        for i,record in enumerate(pool.map(gather,jobs,chunksize=2)):
            for x,y in zip(z,record):x.extend(y)
            log.append(record[-1])
            if i%128==127:print(i+1,flush=True)
        return [np.asarray(q) for q in z],log
    with ProcessPoolExecutor(8) as pool:
        train,t=batch(pool,list(courses('identify'))[:192],stop[:128])
        val,v=batch(pool,courses('validate'),stop[128:])
    a,b,c=train
    u,w,z=val
    decoder=ridge(a[:,:-12],a[:,-12:-6],.00015)
    response=ridge(b[:,:-3],b[:,-3:],.02)
    reach=ridge(c[:,:-1],c[:,[-1]],.18)
    def pred(x,m):return np.einsum('ij,kj->ik',x,m)
    estimates=pred(u[:,:-12],decoder)
    rate=13.79*(2.1+u[:,128]/4)+.4
    lo=np.tile([-.25/.22,-.4/.36,0.],(len(u),2))
    hi=-lo
    lo[:,2::3]=(-34.-rate[:,None])/10
    hi[:,2::3]=(34.-rate[:,None])/10
    stats=dict(learning=list(map(len,train)),heldOut=list(map(len,val)),
        raw=rmse(estimates-u[:,-12:-6]),bounded=rmse(np.clip(estimates,lo,hi)-u[:,-6:]),
        pose=rmse((pred(w[:,:-3],response)-w[:,-3:])/[5,9,.38]),
        persistence=rmse((w[:,2:5]-w[:,-3:])/[5,9,.38]),
        brake=rmse(pred(z[:,:-1],reach)[:,0]-z[:,-1]),
        constant=rmse(z[:,-1]-np.mean(c[:,-1])))
    print(stats,flush=True)
    save('forecast',dict(decoder=decoder.tolist(),response=response.tolist(),reach=reach[0].tolist()))
    save('identification',dict(stats=stats,train=t,validation=v))
if __name__=='__main__':
    if (ROOT/'lock.json').exists():raise RuntimeError('sealed')
    fit()
