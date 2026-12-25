"""Predict pitch excursions and share propulsion during stair deceleration."""
from functools import lru_cache
import json
import numpy as np
from .axle_cases import ROOT
from .grip_reserve import Reserve,CAP
from .grip_online import clip

VERSION='axle-preview-v1'
FEATURES=('error','speed','pitch','gyro','preview','load','grip','front_slip','rear_slip',
          'traction_share','front_drive','rear_drive','braking','forecast_error','reserve','hazard')
LIMIT=np.array([.13,.22,2.8,.13,.22,2.8,.12,.2,2.6,.12,.2,2.6,2.8,2.8,2.6,2.6,.95,.95])

@lru_cache(None)
def model():
    p=json.loads((ROOT/'policy.json').read_text())
    a=np.asarray(p['action'],float)
    if (p['version']!=VERSION or p['features']!=list(FEATURES)
            or a.shape!=(2,len(LIMIT)) or not (abs(a)<=LIMIT).all()):
        raise ValueError('Unexpected axle policy')
    a.flags.writeable=False
    return a,p['tree']


def choose(tree,x):
    while 'mode' not in tree:
        tree=tree['left'] if x[tree['feature']]<=tree['cut'] else tree['right']
    return tree['mode']


class Axle(Reserve):
    def __init__(self,weights=None,exclude=None):
        super().__init__()
        self.axle_weights=weights
        self.exclude=exclude

    def reset(self):
        super().reset()
        self.axle_entry=None
        self.axle_mode=0
        self.slip_pair=(0.,0.)
        self.motion_error=0.
        self.hazard=0.
        self.distribution=0.
        self.correction=np.zeros(6)
        self.axle_ticks=0
        self.applied_axle=None

    def step(self,body,speed,edges,delta,axle,force):
        u=super().step(body,speed,edges,delta,axle,force)
        self.applied_axle=u
        if body[0]<=0. or self.braking<.01 or not self.coord_gain:
            self.hazard=0.
            self.correction*=0.
            return u
        # The filters use only the current IMU, axle odometry and previous estimates.
        f,r=sum(force[:2]),sum(force[2:])
        sf,sr=self.slip_pair
        sf=.65*sf+.35*min(1.,abs(axle[0]-speed)*2.)
        sr=.65*sr+.35*min(1.,abs(axle[1]-speed)*2.)
        self.slip_pair=sf,sr
        p,q=self.support
        confidence=180./(180.+self.uncertainty)
        front=(f+confidence*p)/(1.+2.*sf)
        rear=(r+confidence*q)/(1.+2.*sr)
        b=(front-rear)/(front+rear+80.)
        self.distribution=.58*self.distribution+.42*b
        error=body[0]-speed
        self.motion_error=.58*self.motion_error+.42*error
        pitch=body[3]/10.
        omega=body[4]/.3
        future=pitch+.12*omega
        tilt=clip((abs(future)-.285)/.14)
        deficit=clip((self.motion_error-.112)/.17)
        self.hazard=max(.90*self.hazard,tilt,deficit)
        # A loaded axle can accept more of the propulsion demand. No change
        # to the wheel-speed bounds, servo gains or simulated contact forces.
        pressure=clip((max(u[2],u[5])-3.5)/1.5)
        g=max(self.hazard,pressure)*self.coord_gain
        if g<.01:return u
        if self.axle_entry is None:
            self.axle_entry=[float(v) for v in (self.motion_error,speed,pitch,omega,future,self.share,
                self.risk,sf,sr,self.distribution,u[2],u[5],self.braking,self.uncertainty,
                self.reserve_steps>0,self.hazard)]
            if self.axle_weights is None:
                _,tree=model()
                self.axle_mode=choose(tree,self.axle_entry)
            else:self.axle_mode=1
        if not self.axle_mode:return u
        w=self.axle_weights if self.axle_weights is not None else model()[0][self.axle_mode-1]
        lean=np.tanh(-3.4*future)
        e=np.tanh(4.*(.45*error+.55*self.motion_error))
        load=self.distribution
        h=w[:6]+lean*w[6:12]
        if self.exclude=='posture':h[[0,1,3,4]]=0.
        h[2]+=w[12]*e+w[14]*load
        h[5]+=w[13]*e-w[15]*load
        if self.exclude=='tracking':
            h[2]-=w[12]*e
            h[5]-=w[13]*e
        if self.exclude=='sharing':
            h[2]-=w[14]*load
            h[5]+=w[15]*load
        raw=u+self.hazard*self.coord_gain*h
        if self.exclude!='sharing':
            # Redistribute the positive command approaching a limit into
            # available headroom, with the recipient's estimated contact weight.
            shift=(max(0.,raw[2]-3.25)*(.55-.45*load)*w[16]
                   -max(0.,raw[5]-3.25)*(.55+.45*load)*w[17])
            raw[2]-=shift
            raw[5]+=shift
        self.correction=.25*self.correction+.75*(raw-u)
        self.axle_ticks+=1
        self.applied_axle=np.clip(u+self.correction,-CAP,CAP)
        return self.applied_axle
