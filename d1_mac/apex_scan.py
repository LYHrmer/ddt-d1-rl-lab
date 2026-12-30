from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np,time,sys
from .kite_data import read as prior
from .apex_data import read,save
from .apex_trial import run
from .apex_course import practice
from .cedar_audit import ContactClock

from .apex_policy import condition,Kite,clip
from .vault_policy import Vault

def modulate(u,action,traction=False):
    _,_,sweep,flex,drive=action
    # Continuous coupling to the actual GRU drive. No timer, contact bit,
    # external state-machine or commanded sequence.
    gate=min(1.,max(0.,-.7*u[5]))
    u[3]+=sweep*gate
    u[4]+=flex*gate
    if traction:
        load=min(1.,max(0.,-u[1])*min(1.,max(0.,1.+u[5])))
        u[2]+=drive*load
        u[5]+=drive*load
    else:u[5]+=drive*gate
    return u

class Excitation(Kite):
    def __init__(self,net,goal,mode='apex'):
        super().__init__(net,goal,mode)
        self.apex=net['apex']
        self.option=self.apex.get('force',[0.]*5)
        self.decisions=[]
        self.prefix=[]

    def horizon(self,v):
        ref=Vault.horizon(self,v)
        dx=self.motion(0)-self.position
        trigger=max(1.08,v*ref+.008*self.g[2])
        spare=dx-trigger
        future=self.motion(.02)-self.position-.02*v-trigger
        self.lead_m=0.
        if 0.<spare<.013 and future<-.030:
            ref+=(spare+.0001)/max(v,1.)
        elif self.verified and spare>0. and future>=-.045 and abs(v-self.goal)<=.105 and self.safe:
            lead=self.option[0]
            self.proposals.append([self.tick,spare,lead])
            if lead>spare:
                self.lead_m=spare
                ref=(dx+.00001-.008*self.g[2])/v
        return ref

    def motor(self,x):
        if self.start==self.tick:
            self.decisions.append([self.tick,list(self.option),x.tolist()])
        u=super().motor(condition(x,self.option[1]))
        if u is not None:return modulate(u,self.option,self.apex.get("traction",False))

@lru_cache(None)
def parent():return prior('actor')

def rollout(job):
    s,m=job
    watch=[]
    def capture(r,a,first):
        if first:watch.append(ContactClock(r))
    r=run(s,dict(base=parent(),force=m,traction=s["name"].startswith("apex_inspect")),'sample',capture,controller=Excitation)
    first=r['actions'][0] if r['actions'] else {}
    air=watch[0].summary(r['actions'])
    return dict(s=s['name'],state=r['state'],ok=r['fast'],gap=r['bodyMin'][0],contacts=r['contacts'],
        J=r['end']['joules'],peak=r['peak'],recovery=r['recovery'],act=m,
        launch=first.get('t'),lead=first.get('lead'),flight=air[0] if air else None,
        duration=first.get('duration'),speed=r['rails'][0].get('speed'))

def grid():
    return [[0,0,0,0,0],[.055,0,0,0,0],[0,.065,0,0,0],[0,-.055,0,0,0],[0,.120,0,0,0],
            [0,0,-.28,0,0],[0,0,.28,0,0],[0,0,0,-.28,0],[0,0,0,0,-.6],
            [0,.065,-.25,-.16,0],[0,.035,.25,-.16,0],[.085,.115,0,0,0]]

def main():
    start=time.monotonic()
    with ProcessPoolExecutor(8) as pool:
        scenes=list(practice('identify'))[:40]
        batch=[]
        for row in pool.map(rollout,[(s,m) for s in scenes for m in grid()]):
            batch.append(row)
            if len(batch)%96==0:
                save('scan',batch)
                print(len(batch),round(time.monotonic()-start),flush=True)
if __name__=='__main__':main()
