"""Reconsider stair recovery at each 20 ms control tick, including while recovering."""
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

from .grip_phase import CAP, Phase

ROOT=Path(__file__).parent/'results/stair_feedback'
VERSION='feedback-v1'
FIELDS=('bias','slow','tilt','preview','demand','scarcity','rising','keep','settled',
        'pace','catch','advance','redistribute','unload','front_hip','front_knee',
        'rear_hip','rear_knee','damp_front','damp_rear','transfer','balance','smooth')
LOW=np.array([-2.,0.,0.,0.,-.6,-1.,-.6,0.,-1.2,-2.,-2.,-1.8,-2.,-1.,
              -.115,-.165,-.115,-.165,-.14,-.14,-1.7,-1.7,.04])
HIGH=np.array([-.03,2.,2.,1.4,1.,1.,1.,.85,.0,3.,2.,1.8,2.,1.,
               .115,.165,.115,.165,.14,.14,1.7,1.7,.8])


@lru_cache(None)
def model():
    data=json.loads((ROOT/'policy.json').read_text())
    w=np.asarray(data['action'],float)
    if (data['version']!=VERSION or data['features']!=list(FIELDS) or w.shape!=LOW.shape
            or not ((LOW<=w)&(w<=HIGH)).all()):
        raise ValueError('Invalid stair feedback policy')
    w.flags.writeable=False
    return w


def room(u,contact,slip,sign=1):
    # Normalised command authority, not a measurement of remaining motor power.
    return tuple(c*(1.-.65*s)*max(0.,min(1.,(5.-sign*u[j])/5.))
                 for j,c,s in zip((2,5),contact,slip))


def decide(w,pair,prev,active,lean,error,capacity):
    risk=max(pair)
    need=math.tanh(3.5*error)
    score=(w[0]+w[1]*pair[0]+w[2]*pair[1]+w[3]*min(1.,abs(lean)*2.)
           +w[4]*need+w[5]*max(0.,need)*(1.-capacity)+w[6]*(risk-prev)
           +w[7]*active+w[8]*active*(1.-risk)*(1.-abs(need)))
    return score


def act(w,u,contacts,slip,pair,error,filtered,pitch,gyro,blind=False):
    """Distribute signed wheel demand, shift posture effort toward the supported axle."""
    e=math.tanh(3.8*filtered)
    lean=math.tanh(-3.4*(pitch+.09*gyro))
    rate=math.tanh(-.7*gyro)
    risk=max(pair)
    cmd=w[9]*e+w[10]*math.tanh(3.*(error-filtered))+w[11]*risk
    sign=1 if cmd>=0 else -1
    f,r=room(u,contacts,slip,sign) if not blind else contacts
    capacity=(f+r)*.5
    # Let the better-supported axle take a share of the other axle's demand.
    shift=w[12]*(f-r)/(f+r+.2)
    effort=max(0.,1.+w[13]*(1.-capacity))
    diff=(w[20]*lean+w[21]*rate)*min(f,r)
    h=np.zeros(6)
    for j,k,c,a,d in ((0,14,contacts[0],f,1.),(3,16,contacts[1],r,-1.)):
        h[j]=c*effort*w[k]*lean
        h[j+1]=c*effort*(w[k+1]*lean+w[18+j//3]*rate)
        h[j+2]=cmd*a*max(0.,1.+d*shift)+d*diff
    return h


class Feedback(Phase):
    def __init__(self,weights=None,ablate=None):
        self.feedback_weights=weights
        self.feedback_ablate=ablate
        super().__init__()

    def reset(self):
        super().reset()
        self.checks=self.entries=self.exits=self.active_ticks=self.changes=0
        self.capacity_min=1.
        self.in_recovery=False
        self.last_risk=0.
        self.score=0.
        self.checked=False
        self.reentries=0
        self.episode_entries=0
        self.forced_exits=0
        self.capacity=0.

    def step(self,*args):
        self.checked=False
        out=super().step(*args)
        if not self.checked:
            self.forced_exits+=int(self.in_recovery)
            self.in_recovery=False
            self.last_risk=self.capacity=self.score=0.
            self.episode_entries=0
            self.phase_filter.fill(0.)
        return out

    def respond(self,u,x,angle,gyro,error):
        self.checked=True
        self.checks+=1
        w=model() if self.feedback_weights is None else self.feedback_weights
        available=room(u,self.contact_phase,self.slip_pair)
        self.capacity=sum(available)*.5
        self.capacity_min=min(self.capacity_min,self.capacity)
        blind=self.feedback_ablate=='capacity'
        self.score=decide(w,self.risk_pair,self.last_risk,self.in_recovery,angle+.105*gyro,
                          self.phase_state[0],.5 if blind else self.capacity)
        self.score=self.duration_score(self.score,x,angle,gyro,error)
        self.last_risk=self.instability
        on=self.score>0.
        if self.feedback_ablate=='hold' and self.in_recovery:on=True
        if self.feedback_ablate=='once' and self.episode_entries and not self.in_recovery:on=False
        if on and not self.in_recovery:
            self.entries+=1
            self.reentries+=int(self.episode_entries>0)
            self.episode_entries+=1
        if not on and self.in_recovery:self.exits+=1
        self.in_recovery=self.recovering=on
        self.active_ticks+=int(on)
        if on:
            correction=act(w,u,self.contact_phase,self.slip_pair,self.risk_pair,error,
                           self.phase_state[0],angle,gyro,blind)
            self.phase_filter=w[22]*self.phase_filter+(1.-w[22])*self.coord_gain*correction
        else:
            self.phase_filter.fill(0.)
        self.shape_response(on,u,x,angle,gyro,error)
        if not on and not np.any(self.phase_filter):return u
        for j,c in enumerate(self.contact_phase):
            if not c:self.phase_filter[3*j:3*j+3]=0.
        self.applied_phase=np.clip(u+self.phase_filter,-CAP,CAP)
        self.changes+=int(np.max(abs(self.applied_phase-u))>1.e-9)
        return self.applied_phase

    def duration_score(self,score,x,angle,gyro,error):
        return score

    def shape_response(self,on,u,x,angle,gyro,error):
        """By default there is no control after leaving recovery."""
        return
