"""Signed wheel headroom and shared speed/posture response on braking ramps."""
from functools import lru_cache
import json
import numpy as np
from .grip_axle import Axle,choose
from .grip_reserve import CAP
from .grip_online import clip
from .margin_cases import ROOT

VERSION='margin-v1'
FEATURES=('speed','error','filtered','change','pitch','rate','preview','load','slip',
          'front','rear','braking','support_error','front_phase','rear_phase','risk','prior_response')
LIMIT=np.array([.09,.15,.09,.15,.08,.15,.08,.15,2.6,2.6,1.5,1.5,1.8,1.8,.98,.98,.98,.98,1.1,1.1])


@lru_cache(None)
def model():
    p=json.loads((ROOT/'policy.json').read_text())
    w=np.asarray(p['action'],float)
    if (p['version']!=VERSION or p['features']!=list(FEATURES)
            or w.ndim!=2 or w.shape[1:]!=LIMIT.shape or not (abs(w)<=LIMIT).all()):
        raise ValueError('Invalid margin policy')
    w.flags.writeable=False
    return w,p['tree']


def transfer(front,rear,w,b):
    # Estimate the cost of adding demand of either sign before applying the
    # actual joint limits. The receiving axle must have room in that direction.
    def request(x,y,pos,neg,load):
        sign=1. if x>0. else -1.
        pressure=max(0.,abs(x)-3.35)
        gap=max(0.,5.-sign*y)
        return sign*min(pressure,gap)*(.66+.34*load)*(pos if x>0. else neg)
    shift=request(front,rear,w[14],w[15],-b)-request(rear,front,w[16],w[17],b)
    return shift


class Margin(Axle):
    def __init__(self,weights=None,omit=None):
        super().__init__()
        self.margin_weights=weights
        self.margin_omit=omit

    def reset(self):
        super().reset()
        self.margin_entry=None
        self.margin_mode=0
        self.margin_error=0.
        self.margin_gain=0.
        self.margin_active=False
        self.margin_filter=np.zeros(6)
        self.applied_margin=None

    def step(self,body,speed,edges,delta,axle,force):
        u=super().step(body,speed,edges,delta,axle,force)
        self.applied_margin=u
        if self.braking<.01 or body[0]<=0.:
            self.margin_active=False
            return u
        if not self.margin_active:
            self.margin_active=True
            self.margin_entry=None
            self.margin_mode=0
            self.margin_gain=self.margin_error=0.
            self.margin_filter*=0.
        if not self.coord_gain:
            self.margin_filter*=0.
            self.margin_gain=0.
            return u
        # Fused body estimate and wheel odometry. No physics ground truth.
        err=body[0]-(.82*speed+.18*body[1])
        change=err-self.margin_error
        self.margin_error+=.48*change
        pitch=body[3]/10.
        rate=body[4]/.3
        preview=pitch+.085*rate
        b=self.distribution
        risk=max(clip((abs(preview)-.315)/.135),clip((abs(self.margin_error)-.165)/.16),
                 clip((max(abs(u[2]),abs(u[5]))-3.30)/1.55))
        self.margin_gain=max(risk,.89*self.margin_gain)
        g=self.margin_gain*self.coord_gain
        if g<.01:return u
        front=max((1.-abs(x-.285)/.15 for x,h in edges if .073<h<=.125),default=0.)
        rear=max((1.-abs(x+.027)/.15 for x,h in edges if .073<h<=.125),default=0.)
        front,rear=clip(front),clip(rear)
        if self.margin_entry is None:
            self.margin_entry=list(map(float,(speed,err,self.margin_error,change,pitch,rate,preview,b,
                self.risk,u[2],u[5],self.braking,self.uncertainty,front,rear,risk,self.axle_mode)))
            self.margin_mode=1 if self.margin_weights is not None else choose(model()[1],self.margin_entry)
        if not self.margin_mode:return u
        w=self.margin_weights if self.margin_weights is not None else model()[0][self.margin_mode-1]
        e=np.tanh(4.*(.52*err+.48*self.margin_error))
        dv=np.tanh(4.*change)
        lean=np.tanh(-3.7*preview)
        v=np.zeros(6)
        if self.margin_omit!='legs':
            v[[0,1,3,4]]=w[:4]*lean+w[4:8]*e
            v[1]+=w[18]*.10*front
            v[4]+=w[19]*.10*rear
        if self.margin_omit!='tracking':
            v[2]=e*w[8]*(1.+.55*b)+dv*w[10]
            v[5]=e*w[9]*(1.-.55*b)+dv*w[11]
        v[2]+=w[12]*lean
        v[5]+=w[13]*lean
        raw=u+g*v
        if self.margin_omit!='sharing':
            move=transfer(raw[2],raw[5],w,b)
            raw[2]-=move
            raw[5]+=move
        self.margin_filter=.20*self.margin_filter+.80*(raw-u)
        self.applied_margin=np.clip(u+self.margin_filter,-CAP,CAP)
        return self.applied_margin
