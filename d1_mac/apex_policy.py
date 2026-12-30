"""Launch and rear-axle experiments. Sensor observations and GRU outputs only."""
import numpy as np
from .kite_policy import Kite
from .vault_policy import clip

def condition(x,offset):
    # Option-conditioned input projection. The intercept residual acts on
    # the learned displacement columns. No pose or obstacle truth is used.
    y=x.copy()
    y[9]+=offset
    y[10]+=1.5*offset
    y[11]=clip(y[11]+5.*offset)
    return y

def context(a,x):
    # Scene-independent intercept estimates. Extrapolate the same tracked
    # relative displacement from several histories (optical frames can drop).
    t,end=a.track[-1]
    slopes=[]
    for n in (3,6,10):
        k,old=a.track[-n:][0]
        slopes.append(clip((end-old)/(.02*max(1,t-k)),.85))
    h,d=np.median(a.seen,axis=0)
    v=a.goal-x[1]/5.
    ttc=x[9]/max(1.,v)
    return [a.goal,v,h,d,x[2],x[3],x[13],x[17],a.velocity,a.acc,*slopes,
            a.motion(ttc)-a.position-x[9],a.motion(ttc+.16)-a.position-x[9],
            x[9]-a.goal*.6, a.initial[0]-a.goal*.6, a.initial[1], a.initial[2]]

# Intercept, rear thigh and knee coupling, shared wheel coupling.
# Coupling uses measured wheel feedback and the current recurrent action.
def project(u,x,action):
    _,sweep,flex,drive=action
    load=min(1.,max(0.,-u[1])*min(1.,max(0.,1.+u[5])))
    gate=min(1.,max(0.,-.48*u[5]-.45*x[21]))
    u[3]+=sweep*gate
    u[4]+=flex*gate
    u[2]+=drive*load
    u[5]+=drive*load
    return u

def values(heads,z):
    def dense(w,b,x):
        return np.einsum('ij,j->i',w,x)+b
    def forward(w,b,u,c,v,d):
        return dense(v,d,np.tanh(dense(u,c,np.tanh(dense(w,b,z)))))
    score=np.mean([forward(*head) for head in heads],axis=0)
    return score.reshape(-1,7)

def choose(net,heads,f):
    z=np.clip((np.array(f)-net['center'])*net['scale'],-3.,3.)
    # Return differences are learned within each common state. Predict the
    # limiting axle separately to discourage transferring risk between feet.
    q,front,rear,fast,margin,energy,delay=values(heads,z).T
    beta,temp=net['blend']
    score=q+beta*(np.minimum(front,rear)+.45*margin+.28*fast-.10*energy)
    if temp==0:return list(net['actions'][int(np.argmax(score))])
    p=np.exp((score-score.max())/temp)
    return (np.einsum('i,ij->j',p,net['actions'])/p.sum()).tolist()

class Apex(Kite):
    def __init__(self,net,goal,mode='apex'):
        super().__init__(net,goal,mode)
        self.apex=net['apex']
        self.heads=[[np.asarray(x) for x in h] for h in self.apex.get('heads',[])]
        self.decisions=[]
        self.option=None

    def decide(self,f):
        if 'force' in self.apex:return self.apex['force']
        if self.arm in ('option_mean','all_mean'):return self.cfg['averages']['option']
        m=choose(self.apex,self.heads,f)
        if self.arm=='no_launch':m[0]=0.
        if self.arm=='no_rear':m[1]=m[2]=0.
        if self.arm=='no_drive':m[3]=0.
        return m

    def motor(self,x):
        if self.start==self.tick:
            self.option=None
            self.last=None
            self.initial=(x[9],self.velocity,self.acc)
        if self.option is None and (self.updates>=2 or x[13]<-.45):
            f=context(self,x)
            self.option=self.decide(f)
            self.decisions.append([self.tick,list(self.option),f])
        m=self.option
        u=super().motor(condition(x,m[0]) if m is not None else x)
        if u is not None and self.arm not in ('mean','matched','sequence','all_mean'):
            if m is not None:u=project(u,x,m)
            if self.apex.get('smooth') and self.last is not None:
                u+=.16*(self.last-u)
            self.last=u
        return u
