"""Contact-constrained recovery on the previous wheel-only ablation."""
from functools import lru_cache
import json
import math
import numpy as np
from .grip_margin import Margin
from .grip_reserve import CAP
from .phase_cases import ROOT
from .phase_prediction import features,forecast,risk_model,FIELDS
from .grip_axle import choose

VERSION='phase-v1'
LIMIT=np.array([2.4,1.8,1.5,1.8,.12,.18,.12,.18,.11,.15,.11,.15,1.6,.95])


@lru_cache(None)
def policy():
    data=json.loads((ROOT/'policy.json').read_text())
    w=np.array(data['action'],float)
    if (data['version']!=VERSION or data['features']!=list(FIELDS)
        or len(data['gates'])!=2 or w.ndim!=2 or w.shape[1:]!=LIMIT.shape
        or not (abs(w)<=LIMIT).all() or not all(0.<g<=1. for g in data['gates'])):
        raise ValueError('Invalid phase policy')
    w.flags.writeable=False
    return w,data['gates'],data['tree']


def contact(old,load):
    # Immediate release on unloading, progressive authority after touchdown.
    available=min(1.,max(0.,(load-28.)/176.))
    return min(available,.54*old+.46*available)


def residual(w,u,contacts,error,filtered,pitch,rate,omit=None):
    left,right=contacts if omit!='contact' else (1.,1.)
    base=np.zeros(6)
    if omit!='drive':
        # Translation uses the speed loop. Load and signed headroom decide
        # how much of this forward or braking request each axle can use.
        cmd=w[0]*math.tanh(3.6*filtered)+w[1]*math.tanh(3.4*(error-filtered))+w[2]
        sign=1 if cmd>=0 else -1
        for j,support in ((2,left),(5,right)):
            room=max(0.,CAP[j]-sign*u[j])
            base[j]=sign*min(room,abs(cmd)*support*min(1.,room/1.5))
    if omit!='posture':
        # Body recovery sees IMU motion and contacts, never speed error.
        lean=math.tanh(-3.3*pitch)
        damping=math.tanh(-.7*rate)
        for j,support,k in ((0,left,4),(3,right,6)):
            base[j]=support*(w[k]*lean+w[k+4]*damping)
            base[j+1]=support*(w[k+1]*lean+w[k+5]*damping)
        # Attitude can redistribute wheel effort only in double support.
        diff=(w[3]*lean+w[12]*damping)*min(left,right)
        f,r=u[2]+base[2],u[5]+base[5]
        diff=min(5.-f,5.+r,max(-5.-f,r-5.,diff))
        base[2]+=diff
        base[5]-=diff
    return base


class Phase(Margin):
    def __init__(self,action=None,threshold=None,disable=None):
        super().__init__(omit='legs')
        self.phase_action=action
        self.threshold=threshold
        self.disable=disable

    def reset(self):
        super().reset()
        self.phase_state=(0.,)*4
        self.contact_phase=(0.,0.)
        self.risk_pair=(0.,0.)
        self.instability=0.
        self.recovering=False
        self.phase_mode=0
        self.phase_decided=False
        self.entry_risk=None
        self.selected_mode=0
        self.peak_prediction=0.
        self.phase_steps=0
        self.last_phase=None
        self.phase_filter=np.zeros(6)
        self.applied_phase=None

    def step(self,body,speed,edges,delta,axle,force):
        u=super().step(body,speed,edges,delta,axle,force)
        self.applied_phase=u
        self.recovering=False
        self.instability=0.
        self.risk_pair=(0.,0.)
        if self.braking<.01 or body[0]<=0.:
            self.phase_mode=0
            self.phase_decided=False
            self.phase_state=(0.,)*4
            self.contact_phase=(0.,0.)
            self.phase_filter*=0.
            self.last_phase=None
            return u
        if not self.coord_gain:
            self.phase_filter*=0.
            self.contact_phase=(0.,0.)
            return u
        lf,lr=sum(force[:2]),sum(force[2:])
        self.contact_phase=(contact(self.contact_phase[0],lf),contact(self.contact_phase[1],lr))
        angle,gyro=body[3]/10.,body[4]/.3
        row=(body[0],speed,body[1],angle,gyro,u[2],u[5],self.share,self.distribution,
             self.hazard,self.coord_gain,axle[0],axle[1],lf,lr)
        x,self.phase_state=features(row,self.phase_state)
        self.risk_pair=forecast(x,risk_model())
        self.instability=max(self.risk_pair)
        if self.disable=='prediction':
            self.instability=float(abs(angle)>.46 or speed<.14)
        self.peak_prediction=max(self.peak_prediction,self.instability)
        return self.respond(u,x,angle,gyro,body[0]-speed)

    def respond(self,u,x,angle,gyro,error):
        if self.phase_action is None:
            actions,gates,tree=policy()
        else:
            actions,gates,tree=(self.phase_action,),(self.threshold,)*2,None
        if not self.phase_decided:
            j=int(self.risk_pair[1]>self.risk_pair[0])
            if self.instability<gates[j]:return u
            self.phase_decided=True
            self.entry_risk=self.instability
            self.phase_mode=1 if tree is None else choose(tree,x)
            if self.phase_mode:self.selected_mode=self.phase_mode
        if not self.phase_mode:return u
        w=actions[self.phase_mode-1]
        self.recovering=True
        self.phase_steps+=1
        # Release the additional command smoothly once the disturbance is gone.
        self.last_phase=max(self.instability,(self.last_phase or 0.)*abs(w[13]))
        amp=self.coord_gain*self.last_phase
        correction=amp*residual(w,u,self.contact_phase,error,self.phase_state[0],
                                angle,gyro,self.disable)
        self.phase_filter=.23*self.phase_filter+.77*correction
        if self.disable!='contact':
            for j,load in enumerate(self.contact_phase):
                if not load:self.phase_filter[3*j:3*j+3]=0.
        self.applied_phase=np.clip(u+self.phase_filter,-CAP,CAP)
        return self.applied_phase
