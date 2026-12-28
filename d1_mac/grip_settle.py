"""Learn when to release a recovery and how to carry load after release."""
from functools import lru_cache
from hashlib import sha256
import json
import math
import numpy as np
from .grip_feedback import Feedback,room,ROOT as PRIOR
from .settle_cases import ROOT,WINDOW

VERSION='settle-v1'
FIELDS=('short_hold','uncertain','release','reentry','urgent','reconsider','time_scale',
        'drive','front_hip','front_knee','rear_hip','rear_knee','differential',
        'landing_drive','landing_knee','landing_pitch','landing_rate','entry')
LOW=np.array([0.,0.,0.,0.,0.,-.14,3.,-1.4,-.075,-.13,-.075,-.13,-1.4,-1.5,-.10,-.11,-.09,-.12])
HIGH=np.array([.42,.35,.33,.45,.5,.14,24.,1.4,.075,.13,.075,.13,1.4,1.5,.10,.11,.09,.12])


def signatures():
    files={'policy.json':ROOT/'policy.json','feedback':PRIOR/'policy.json',
           'risk':PRIOR.parent/'stair_phase/risk.json'}
    return {k:sha256(p.read_bytes()).hexdigest() for k,p in files.items()}


@lru_cache(None)
def model():
    p=json.loads((ROOT/'policy.json').read_text())
    w=np.asarray(p['action'],float)
    if p['version']!=VERSION or p['features']!=list(FIELDS) or w.shape!=LOW.shape or not ((w>=LOW)&(w<=HIGH)).all():
        raise ValueError('Invalid settle weights')
    w.flags.writeable=False
    return w


class Settle(Feedback):
    def __init__(self,settle_weights=None,disable=None):
        self.settle_weights=settle_weights
        self.omit_settle=disable
        super().__init__()

    def reset(self):
        super().reset()
        self.clear_settle()

    def clear_settle(self):
        self.settle_ready=0.
        self.settle_age=0
        self.after_exit=WINDOW
        self.settle_release=False
        self.load_memory=None

    def step(self,*args):
        out=super().step(*args)
        if not self.checked:self.clear_settle()
        return out

    def duration_score(self,score,x,angle,gyro,error):
        self.sw=model() if self.settle_weights is None else self.settle_weights
        w=self.sw
        a,b=self.contact_phase
        # A single axle can support the body. Penalise fast load migration,
        # slip and rotation without requiring both axles to remain grounded.
        shift=abs(self.share-self.load_memory) if self.load_memory is not None else 0.
        self.load_memory=self.share
        slip=sum(c*s for c,s in zip((a,b),self.slip_pair))/(a+b+.01)
        solid=max(a,b)*math.exp(-7.*shift-.25*abs(gyro)-.8*slip)
        self.settle_ready=min(max(a,b),.68*self.settle_ready+.32*solid)
        if self.omit_settle=='timing':return score
        risk=self.instability
        if self.in_recovery:
            age=math.exp(-self.settle_age/w[6])
            return (score+w[0]*age+w[1]*(1.-self.settle_ready)*(1.-age*.5)
                    -w[2]*(1.-age)*self.settle_ready*(1.-risk))
        if self.after_exit<WINDOW:
            # A deteriorating state may return immediately. No cooldown lock.
            return (score+(1.-self.after_exit/WINDOW)*(w[4]*risk-w[3]*(1.-risk))
                    +w[5]*math.tanh(4.*self.phase_state[0]))
        return score+w[17]

    def shape_response(self,on,u,x,angle,gyro,error):
        w=self.sw
        if on:
            self.settle_age+=1
            self.after_exit=WINDOW
        else:
            self.after_exit=0 if self.settle_age else min(self.after_exit+1,WINDOW)
            self.settle_age=0
        self.settle_release=self.after_exit<WINDOW
        if self.omit_settle=='landing' and self.settle_release:return
        if self.omit_settle=='action' and on:return
        if not (on or self.settle_release):return
        # New commands after exit are based on fresh load observations,
        # never a retained copy of the previous active command.
        f,r=self.contact_phase
        err=math.tanh(4.*self.phase_state[0])
        lean=math.tanh(-3.*angle)
        damping=math.tanh(-.55*gyro)
        u0=u+self.phase_filter
        h=np.zeros(6)
        if on:
            scale=.25+.75*max(self.instability,1.-self.capacity)
            push=w[7]*err
            diff=w[12]*self.distribution
            h[0],h[1]=f*w[8]*lean,f*w[9]*lean
            h[3],h[4]=r*w[10]*lean,r*w[11]*lean
        else:
            scale=(1.-self.after_exit/WINDOW)*(1.-.65*self.settle_ready)
            push=w[13]*err
            diff=0.
            tilt=w[15]*lean+w[16]*damping
            h[1]=f*(tilt-w[14]*self.share)
            h[4]=r*(-tilt+w[14]*self.share)
        for k,j,demand in ((0,2,push+diff),(1,5,push-diff)):
            h[j]=demand*room(u0,self.contact_phase,self.slip_pair,1 if demand>0 else -1)[k]
        self.phase_filter+=self.coord_gain*scale*h
