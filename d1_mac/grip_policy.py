"""Slip-conditioned stair residual on top of the regular camera/IMU policy."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent/'results/grip_stairs'
FIELDS = ('front_wheel','rear_wheel','speed','tilt','front_swing','rear_swing',
          'front_support','rear_support','front_knee','rear_knee')
LIMIT = np.array([3.,3.,3.,2.,.045,.045,.055,.055,.10,.10])


@lru_cache(None)
def load():
    data = json.loads((ROOT/'policy.json').read_text())
    control = np.array(data['control'],float)
    if list(FIELDS)!=data['fields'] or control.shape!=LIMIT.shape or not (abs(control)<=LIMIT).all():
        raise ValueError('Invalid stair residual')
    return tuple(control.tolist())


class Grip:
    def __init__(self,w=None):
        self.w = load() if w is None else tuple(w)
        self.ticks = self.slip = self.peak = self.active = 0

    def step(self,body,speed,edges,delta):
        # Rolling estimate from encoder FK vs integrated IMU. Only sample
        # during launch so airborne wheels cannot trigger a new intervention.
        if body[0]<=0:
            self.ticks = self.slip = self.peak = 0
            return delta
        if self.ticks<16:
            self.ticks += 1
            self.slip = .5*self.slip+.5*max(0.,float(body[1])-speed)
            self.peak = max(self.peak,self.slip)
        if self.peak<.025:
            return delta
        return self.residual(body,speed,edges,delta)

    def residual(self,body,speed,edges,delta):
        a = max((min(1.,(.53-x)/.17,(x+.36)/.12) for x,h in edges if .073<h<=.125),default=0.)
        if a<=0:
            return delta
        self.active += 1
        e = max(-1.,min(1.,(body[0]-speed)*4))
        k = max(0.,min(1.,(-body[3]*.1-.025-body[4]*(.04/.3))*7))
        f,r = max(0.,-delta[1]*2.5),max(0.,-delta[4]*2.5)
        t,u = max(0.,delta[1]*2.5),max(0.,delta[4]*2.5)
        p0,p1,v,tilt,fo,ro,fe,re,fk,rk = self.w
        bias = [fo*f+fe*t,fk*f,p0+v*e+tilt*k,ro*r+re*u,rk*u,p1+v*e+tilt*k]
        return np.clip(delta+a*np.array(bias),[-.25,-.40,-5.]*2,[.25,.40,5.]*2)
