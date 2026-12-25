"""Causal two-frame support model and adaptive braking transfer for tall stairs."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .grip_adaptive import Adaptive
from .grip_online import clip

ROOT = Path(__file__).parent/'results/grip_wide'
VERSION = 'wide-force-1'


def observation(body,speed,dv,force,axle,delta,out,support,sigma,risk,edges):
    # The depth track supplies the relative distances to the nearest active risers.
    offsets = [min((x for x,h in edges if x>t and .073<h<.125),default=1.) for t in (-.32,.03)]
    return np.asarray([body[0],speed,dv,*support,sum(force[:2]),sum(force[2:]),
                       *body[3:5],*axle,*delta,*out,sigma,risk,*offsets],float)


def network(data):
    layers = tuple(np.asarray(a,float) for a in data)
    shapes = [(54,), (54,), (54,48), (48,), (48,32), (32,), (32,3), (3,)]
    if [a.shape for a in layers]!=shapes or not all(np.isfinite(a).all() for a in layers):
        raise ValueError('Invalid wide force predictor')
    for a in layers:
        a.flags.writeable=False
    return layers


def predict(x,model):
    mean,scale,a,b,c,d,e,f = model
    h = np.tanh(np.einsum('...i,ij->...j',(x-mean)*scale,a) + b)
    return np.maximum(0.,np.einsum('...i,ij->...j',np.tanh(np.einsum('...i,ij->...j',h,c) + d),e) + f)


# Match the normal range of the underlying camera stair gait.
LIMIT = np.array([.09,.14,2.7,.14,.16,2.7,.12,.10,2.8,.12,.10,2.8])
LOW,HIGH=-LIMIT,LIMIT

def scales(command):
    return clip((.56-command)/.028),clip((command-.68)/.045)

def onset(x):
    return any(scales(x[0])) and min(x[-2:])<.185

@lru_cache(None)
def load():
    data=json.loads((ROOT/'policy.json').read_text())
    ctrl=np.asarray(data['control'],float)
    if (data['version']!=VERSION or ctrl.shape!=(3,12) or not (abs(ctrl)<=LIMIT).all()):
        raise ValueError('Invalid wide action policy')
    ctrl.flags.writeable=False
    return network(data['network']),ctrl


class Wide(Adaptive):
    def __init__(self,weights=None):
        super().__init__()
        self.net,self.control = load() if weights is None else weights

    def reset(self):
        super().reset()
        self.last = None
        self.count = 0
        self.fired = False

    def step(self,body,speed,edges,delta,axle,force):
        dv = 0. if self.prev_speed is None else speed-self.prev_speed
        out=super().step(body,speed,edges,delta,axle,force)
        if body[0]<=0:
            return out
        x=observation(body,speed,dv,force,axle,delta,out,self.support,self.uncertainty,self.risk,edges)
        prev=self.last
        self.last=x
        if out is delta:
            return out
        front,rear,error=predict(np.concatenate((x,x if prev is None else prev)),self.net)
        self.support = front,rear
        self.uncertainty=error
        self.fired=False

        if not onset(x):
            return out
        slow,fast=scales(x[0])
        self.fired=True
        self.count+=1
        if len(self.control)==2: # Unmixed CEM training
            low=self.control[0]
        else:
            t=clip(max((.475-x[0])/.020,(x[0]-.525)/.030))
            low=(1.-t)*self.control[0]+t*self.control[2]
        a,b,c,d,e,f,g,h,j,k,l,m = slow*low+fast*self.control[1]
        # Thigh and knee shaping at take-off, driven by camera edge distance.
        dx=x[-2]
        swing=clip((.18-dx)/.15)*clip((dx+.20)/.16)
        push=clip((-.11-dx)/.1)
        lead=(front-rear)/(front+rear+error+100.)
        decel=clip((body[0]-speed-.8*dv)*3.)*(.85+.30*lead)
        u=swing*(1.+.3*lead)
        v=push*(1.-.3*lead)
        corr=[u*a+v*g,u*b+v*h,u*c+(decel+v)*j,
              u*d+v*k,u*e+v*l,u*f+(decel+v)*m]
        return np.clip(out+corr,[-.25,-.40,-5.]*2,[.25,.40,5.]*2)
