"""Offline recording. Only measured packets, teacher decisions and offline route returns."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import os
from .kite_policy import Kite
from .kite_eval import actor
from .apex_trial import run
from .nova_course import courses
from .nova_input import packet
from .nova_data import save

class Recorder(Kite):
    def __init__(self,*args):
        super().__init__(*args)
        self.decisions=[]
        self.last=np.zeros(6)

    def motion(self,dt):
        return super().motion(dt) if self.track else self.position

    def horizon(self,v):
        h=super().horizon(v)
        self.target=v*h+.008*self.g[2]
        return h

    def observe(self,view,pos,v,yaw,up):
        super().observe(view,pos,v,yaw,up)
        self.obs=packet(self,pos,v,*self.inputs,self.active)

    def update(self,view,pos,v,*inputs):
        self.target=np.nan
        self.inputs=inputs
        self.obs=None
        self.active=self.start is not None
        cmd=super().update(view,pos,v,*inputs)
        if self.obs is not None:
            self.decisions.append([*self.obs,v,self.target,self.start==self.tick,self.active and self.start is None])
        self.last=np.array(self.effects[-1][2:]) if self.stage=='gru' else np.zeros(6)
        return cmd


def job(s):
    a=run(s,dict(base=actor('kite')),'kite',controller=Recorder)
    return np.array(a.pop('decisions'),float),dict(name=s['name'],fast=a['fast'],state=a['state'],
        reason=a['reason'],speed=s['speed'],n=len(s['sequence']),starts=len(a['actions']),hits=a['contacts'],
        lengths=[e.get('duration') for e in a['actions']])

if __name__=='__main__':
    samples=list(courses('train'))
    xs=[];info=[]
    with ProcessPoolExecutor(7) as pool:
        for x,r in pool.map(job,samples,chunksize=2):
            xs.append(x);info.append(r)
            if len(xs)%32==0:print(len(xs),sum(i['fast'] for i in info),flush=True)
    np.savez_compressed(os.environ['W']+'/teacher.npz',*xs)
    save('teacher',info)
