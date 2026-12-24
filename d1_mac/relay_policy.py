"""Contact-aware residual for four independent legs and two drive axles."""
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .quad_policy import clip
from .traction_policy import Traction, load as previous

FILE=Path(os.environ.get('D1_RELAY_POLICY',Path(__file__).parent/'results/relay/policy.json'))
VERSION='D1-relay-v1'
KEYS=('front_preview','rear_preview','front_hip','rear_hip','contact','steer_load','rear_load',
      'lower_preview','pitch_flex','drive','axle_transfer','rear_peak','damping','preview_speed')
LOW=np.array([-.035,-.03,-.16,-.16,.08,-1.,-1.,-.025,-.50,-1.6,-2.,-1.,-1.3,-.16])
HIGH=np.array([.038,.05,.16,.16,1.5,1.5,2.,.125,1.6,1.6,2.,1.,2.,.18])
STD=np.array([.010,.013,.045,.04,.23,.45,.5,.035,.30,.45,.55,.23,.58,.066])
INIT=np.array([-.004,.009,0.,0.,.53,.25,.5,.055,.35,.25,.2,.06,-.25,0.])
BASE=np.array([0.,0.,0.,0.,1.,1.,1.,0.,0.,0.,0.,0.,0.,0.])


def check(w):
    w=np.asarray(w,float)
    if w.shape!=INIT.shape or not (np.isfinite(w)&(w>=LOW)&(w<=HIGH)).all():
        raise ValueError('Invalid Relay weights')
    return w


def save(path,w):
    path.parent.mkdir(exist_ok=True,parents=True)
    data=dict(version=VERSION,parameters=dict(zip(KEYS,check(w).tolist(),strict=True)))
    path.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')


@lru_cache(maxsize=4)
def load(path=FILE):
    data=json.loads(path.read_text())
    if data.get('version')!=VERSION or set(data['parameters'])!=set(KEYS):
        raise ValueError('Wrong Relay policy')
    return check([data['parameters'][k] for k in KEYS])


class Relay(Traction):
    def __init__(self,weights=None,*,feedback=True):
        a=previous().copy()
        self.u=u=tuple(map(float,check(weights) if weights is not None else load()))
        # Keep the archived Traction model intact. Scale only this instance.
        super().__init__(a,feedback=feedback)
        t=list(self.a)
        for i,v in zip((0,13,14),u[4:7]):
            t[i]*=v
        self.a=tuple(t)
        w=list(self.w)
        for j,v in zip((0,1,6,7,5,12),(*u[:4],u[11],u[12])):
            w[j]+=v
        self.w=tuple(w)

    def reset(self):
        super().reset()
        self.assist=[0.,0.]
        self.load=0.
        self.pitch_fold=0.

    def surface(self,b,j,ax,lead):
        lead+=self.u[13]*clip(self.map.v-.6,.25)
        if not b:
            # The lower front wheel can stay loaded longer when its partner
            # has a taller leading edge. Both heights come from the camera.
            other=max(self.map.sample(1-j,ax+v) for v in (0.,.07,.14))
            here=max(self.map.sample(j,ax+v) for v in (0.,.07,.14))
            lead-=self.u[7]*max(0.,min(1.,(other-here)/.035))
        return super().surface(b,j,ax,max(.025,lead))

    def step(self,depth,rot,gyro,speed,cmd,delta,velocity):
        legs,d,turn=super().step(depth,rot,gyro,speed,cmd,delta,velocity)
        active=min(1.,max(abs(v) for v in self.flex)*3.)
        balance=clip((sum(self.force[:2])-sum(self.force[2:]))/400.,1.) if self.feedback else 0.
        self.load+=.4*(balance-self.load)
        pitch=math.atan2(-rot[2,0],math.hypot(rot[2,1],rot[2,2]))
        # Shorten rear stance when the nose drops, with a bounded slew.
        fold=clip(self.u[8]*pitch*active,.11)
        self.pitch_fold+=clip(fold-self.pitch_fold,.035)
        for j in (2,3):
            legs[j,2]=clip(legs[j,2]-self.pitch_fold,.4)
            legs[j,1]=clip(legs[j,1]+self.pitch_fold*self.w[7],.25)
        for i,sign in enumerate((1.,-1.)):
            k=3*i+2
            request=active*(self.u[9]+sign*self.u[10]*self.load)
            self.assist[i]=float(clip(d[k]+request,5.)-d[k])
            d[k]+=self.assist[i]
        return legs,d,turn
