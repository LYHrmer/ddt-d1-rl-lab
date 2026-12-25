"""Forecast uncertainty in N and advance the axle handover under loss of momentum."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .grip_load import Predictive, features
from .grip_online import clip

ROOT = Path(__file__).parent/'results/grip_adaptive'
VERSION = 'D1-uncertain-load-1'
LOW = np.array([-.17, -.19, -2., -.20, -.19, -2., .48])
HIGH = np.array([.22, .36, 4., .19, .30, 4., .92])
FIELDS = ('front_thigh','front_knee','front_wheel','rear_thigh','rear_knee','rear_wheel','decay')


def context(x, estimate, last_force):
    f,b = x[6:8]
    df,db = f-last_force[0],b-last_force[1]
    ef,eb = estimate[0]/500.-f,estimate[1]/500.-b
    return (*x,df,db,abs(df),abs(db),ef,eb,abs(ef),abs(eb),abs(x[12]),
            x[12]*f,x[12]*b,x[2]*f,x[2]*b,df*x[9],db*x[11])


def gain(command,speed,dv,action,front,sigma,lead=.62):
    # The upper side of the predicted front load is relevant when acceleration
    # is already negative. Under uncertainty also require a real speed deficit.
    flex = clip((-max(action[1],action[4])-.25)/.09)
    braking = clip((-dv-.115)/.075)*clip((lead-speed/command)/.20)
    risk = clip((front+1.6*sigma-180.)/310.)
    return flex*braking*risk


@lru_cache(None)
def load():
    data = json.loads((ROOT/'policy.json').read_text())
    action, model = (np.asarray(data[k],float) for k in ('control','model'))
    if (data['version']!=VERSION or data['fields']!=list(FIELDS)
        or model.shape!=(38,3) or not np.isfinite(model).all()
        or action.shape!=LOW.shape or not ((LOW<=action)&(action<=HIGH)).all()):
        raise ValueError('Invalid adaptive load policy')
    action.flags.writeable = model.flags.writeable = False
    lead = float(data["lead"])
    if not .55<=lead<=.9:
        raise ValueError("Invalid speed deficit threshold")
    ramp = tuple(data["ramp_N"])
    if len(ramp)!=2 or not (0<=ramp[0]<=100 and 0<ramp[1]<=150):
        raise ValueError("Invalid uncertainty ramp")
    return action,model,lead,ramp


class Adaptive(Predictive):
    def __init__(self,weights=None):
        super().__init__()
        self.transfer,self.model,self.lead,self.ramp = load() if weights is None else weights

    def reset(self):
        super().reset()
        self.last_force = (0.,0.)
        self.uncertainty = self.adaptive_gain = 0.
        self.interventions = 0

    def step(self,body,speed,edges,delta,axle,force):
        dv = 0. if self.prev_speed is None else speed-self.prev_speed
        out = super().step(body,speed,edges,delta,axle,force)
        previous = self.last_force
        self.last_force = sum(force[:2])/500.,sum(force[2:])/500.
        if out is delta:
            self.uncertainty = self.adaptive_gain = 0.
            return out
        x = features(body,speed,axle,force,delta,dv)
        offsets = np.asarray(context(x,self.support,previous)) @ self.model
        self.support = np.maximum(0.,self.support+offsets[:2])
        self.uncertainty = max(0.,offsets[2])
        weight = gain(body[0],speed,dv,out,self.support[0],self.uncertainty,self.lead)
        # Low error leaves the original load transfer intact. A smooth ramp
        # prevents weak braking with high confidence from triggering a pulse.
        if self.ramp:
            floor,width = self.ramp
            weight *= clip((self.uncertainty-floor)/width)
        self.adaptive_gain = max(weight,self.transfer[-1]*self.adaptive_gain)
        if self.adaptive_gain<.03:
            return out
        self.interventions += 1
        return np.clip(out+self.adaptive_gain*self.transfer[:6],[-.25,-.4,-5.]*2,[.25,.4,5.]*2)
