"""Contact-conditioned rate and support control for the sensor-only hierarchy."""
from functools import lru_cache
from hashlib import sha256
import json
import math
import numpy as np
from .grip_delta import Delta,signatures as parent
from .sense_estimator import ROOT

KEYS=('load_front','load_rear','demand','balance','pitch','brake','step_front','step_rear')
SCALE=(.025,.025,.23,.22,.16,.16,.015,.015)
VERSION='sense-1'


def dependencies():
    return dict(parent(),estimator=sha256((ROOT/'estimator.json').read_bytes()).hexdigest())


def signatures():
    return dict(dependencies(),**{k:sha256((ROOT/(k+'.json')).read_bytes()).hexdigest()
                                  for k in ('policy','router')})


@lru_cache(None)
def load():
    d=json.loads((ROOT/'policy.json').read_text())
    if d['version']!=VERSION or d['base']!=dependencies() or d['keys']!=list(KEYS):
        raise ValueError('Incompatible sensor policy')
    return d['params']


class Sense(Delta):
    sensor_policy=True

    def __init__(self,params=None,disable=None):
        z=np.asarray(load() if params is None else params,float)
        if z.shape!=(len(KEYS),) or not np.all(abs(z)<=3.):
            raise ValueError('Bad Sense residual')
        self.gains=tuple(map(float,z*SCALE))
        super().__init__(disable=disable)

    def eligible(self,i):
        return self.contact_phase[i]>0.

    def step(self,body,speed,edges,delta,axle,force):
        a,b,drive,split,pitch,brake,front,rear=self.gains
        load=[x*(1.+(a if i<2 else b)) for i,x in enumerate(force)]
        u=super().step(body,speed,edges,delta,axle,load)
        if not self.checked or self.risk<=.18 or not self.active:
            return u
        # Keep the inherited activation, contact confidence and joint/rate bounds.
        g=min(1.,(self.risk-.18)*5.)
        debt=math.tanh(5.*(body[0]-speed))
        bias=(sum(load[:2])-sum(load[2:]))/(sum(load)+80.)
        turn=split*bias+pitch*math.tanh(body[3]+body[4])
        thrust=drive*debt+brake*max(0.,-debt)
        u=u.copy()
        for i,(rate,lift) in enumerate(((thrust+turn,front),(thrust-turn,rear))):
            if not self.eligible(i):
                continue
            j=i*3
            contact=min(1.,min(load[2*i:2*i+2])/85.)
            u[j+2]=max(-5.,min(5.,u[j+2]+g*contact*rate))
            swing=min(1.,max(0.,float(delta[j+1])*4.))
            u[j+1]=max(-.4,min(.4,u[j+1]+g*swing*lift))
        return u
