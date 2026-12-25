"""Continuous redistribution of propulsion during a commanded slowdown."""
from functools import lru_cache
import json
import numpy as np

from .grip_online import clip
from .grip_reserve_steady import Steady
from .reserve_cases import ROOT
from .reserve_context import context, enabled, FEATURES

VERSION='reserve-v1'
LIMIT=np.array([.15,.25,4.,.15,.25,4., .12,.22,3.,.12,.22,3., .60,.55,3.,3.])
CAP=np.array([.25,.40,5.]*2)

@lru_cache(None)
def policy():
    p=json.loads((ROOT/'policy.json').read_text())
    a=np.asarray(p['action'],float)
    if (p['version']!=VERSION or p['features']!=list(FEATURES)
            or a.shape!=LIMIT.shape or not (abs(a)<=LIMIT).all()):
        raise ValueError('Invalid reserve policy')
    a.flags.writeable=False
    return a,p['tree']


class Reserve(Steady):
    def __init__(self,action=None,omit=None):
        super().__init__()
        self.reserve_action=action
        self.omit=omit

    def reset(self):
        super().reset()
        self.share=0.
        self.error=0.
        self.intensity=0.
        self.prev_output=None
        self.reserve_steps=0
        self.recovery_enabled=None

    def step(self,body,speed,edges,delta,axle,force):
        out=super().step(body,speed,edges,delta,axle,force)
        f,r=sum(force[:2]),sum(force[2:])
        p,q=self.support
        ratio=(f-r)/(f+r+65.)
        forecast=(p-q)/(p+q+self.uncertainty+90.)
        self.share=.64*self.share+.18*(ratio+forecast)
        # Combine the velocity estimates from the IMU/odometry stack and
        # contact kinematics. Reject single-tick discrepancies during flight.
        error=body[0]-(.64*speed+.36*body[1])
        self.error=.66*self.error+.34*error
        old=self.prev_output
        self.prev_output=out
        if self.braking<.01 or body[0]<=0 or not self.coord_gain:
            self.intensity=0.
            return out
        demand=clip((self.error-.075)/.135)
        attitude=clip((abs(body[3]+.8*body[4])-3.65)/1.30)
        self.intensity=max(.92*self.intensity,demand,attitude)
        g=self.intensity*self.coord_gain
        if g<.005:return out
        if self.reserve_action is None:
            w,tree=policy()
            if self.recovery_enabled is None:
                self.recovery_enabled=enabled(tree,context(self,body,speed,axle,force))
            if not self.recovery_enabled:
                return out
        else:
            w=self.reserve_action
        b=self.share
        pitch=max(-1.,min(1.,-body[3]*.32-.4*body[4]))
        if self.omit=='transfer':b=0.
        # Opposite sign on the second axle redistributes leg extension as
        # support migrates. Keep the reserve adjustment inside the actual cap.
        h=g*(w[:6]+b*w[6:12])
        h[1]+=g*.10*pitch
        h[4]-=g*.10*pitch
        dv=max(-1.,min(1.,self.error*4.))
        h[2]+=g*(w[14]*dv+w[12]*max(0.,out[5]-3.))
        h[5]+=g*(w[15]*dv+w[13]*max(0.,out[2]-3.))
        if self.omit=='drive':h[2]=h[5]=0.
        result=np.clip(out+h,-CAP,CAP)
        if old is not None and self.omit!='transfer':
            result+=g*.20*(old-result)
        self.reserve_steps+=1
        self.prev_output=result
        return result
