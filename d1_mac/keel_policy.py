"""Causal obstacle tracking, stopping envelope and independent axle policy."""
from pathlib import Path
import math
import numpy as np
from .axis_policy import Axis,clip

ROOT=Path(__file__).parent/'results/keel'
SIZE=32


def fit(track):
    """Local harmonic Taylor basis. Regularize curvature under sparse depth."""
    t,x=track[-1]
    if len(track)<3:return x,0.,0.
    # The frequency is a prior, not an input from the environment.
    w=2.18
    a=b=aa=ab=bb=u=au=bu=0.
    for k,y in track:
        phi=w*(k-t)*.02
        r=math.sin(phi)/w
        s=(1-math.cos(phi))/(w*w)
        a+=r
        b+=s
        aa+=r*r
        ab+=r*s
        bb+=s*s
        u+=y-x
        au+=r*(y-x)
        bu+=s*(y-x)
    n=len(track)
    A=aa-a*a/n+.00028
    B=ab-a*b/n
    C=bb-b*b/n+.000045
    D=au-a*u/n
    E=bu-b*u/n
    v=clip((D*C-E*B)/(A*C-B*B),.78)
    acc=clip((A*E-D*B)/(A*C-B*B),1.8)
    return x+clip((u-v*a-acc*b)/n,.006),v,acc


class Keel(Axis):
    def __init__(self,net,goal,mode='keel'):
        super().__init__(net,goal,mode)
        self.k=np.asarray(net['keel'],dtype=float)
        self.preload=float(self.g[4])
        self.hazards=[]
        self.bound=self.closing=0.
        self.head=np.zeros((2,3,8))
        self.head[:,0,:]=self.k[:16].reshape(2,8)
        self.head[:,1,:3]=self.k[16:22].reshape(2,3)
        self.head[:,2,:3]=self.k[22:28].reshape(2,3)
        self.adjust=0.

    def motion(self,dt):
        if self.mode=='legacy_prediction':return super().motion(dt)
        t=dt+.02*(self.tick-self.track[-1][0])
        w=2.18
        displacement=self.velocity*math.sin(w*t)/w+self.acc*(1.-math.cos(w*t))/(w*w)
        return self.centre+clip(displacement,.36)

    def guard(self,view,pos,v,yaw):
        if self.mode=='late_brake' or self.start is not None:return
        if not view or not .96<view['distance']<2.80:return
        front=view['front']*math.cos(yaw)
        # Never infer a valid landing from a missing exposure. Early stopping
        # uses repeated dimensional violations; the original near guard stays.
        invalid=view['height']>.135 or view['depth']>.19
        if not invalid:
            self.hazards=[]
            return
        x=front+pos
        if self.hazards and (self.tick-self.hazards[-1][0]>12 or abs(x-self.hazards[-1][1])>.15):
            self.hazards=[]
        self.hazards=(self.hazards+[(self.tick,x)])[-8:]
        if len(self.hazards)<2:return
        k,y=self.hazards[0]
        self.closing=clip((y-x)/(.02*(self.tick-k)),.85)
        # Wheel envelope, measurement+action delay, braking travel, and
        # bounded approach over a two-second hold including possible reversal.
        approach=max(.44,min(.68,.40+.72*max(0.,self.closing)))
        self.bound=.46+.12*v+v*v/4.55+approach
        if front<=self.bound:self.reason='envelope'

    def observe(self,view,pos,v,yaw,up):
        self.guard(view,pos,v,yaw)
        if self.reason:return
        if self.mode=='legacy_prediction':
            return super().observe(view,pos,v,yaw,up)
        active=self.start is not None
        if active and (self.phase>=15 or self.mode=='no_update'):return
        if view and (.65 if active else .96)<view['distance']<(1.7 if active else 2.8):
            x=view['distance']*math.cos(yaw)+pos
            if view['landing']!='clear' or not .025<=view['height']<=.135 or view['depth']>.19:
                if not active and view['distance']<1.7:self.reason='landing'
            elif self.track and abs(self.motion(0)-x)>.04:
                if not active:self.reason='inconsistent'
            else:
                self.track=(self.track+[(self.tick,x)])[-10:]
                self.centre,self.velocity,self.acc=fit(self.track)
                if active:self.updates+=1
                else:
                    self.seen=(self.seen+[(view['height'],view['depth'])])[-5:]
                    if len(self.seen)>=3:
                        h,d=np.median(self.seen,axis=0)
                        self.relief=clip((h-.095)*20+(d-.05)*4)
                        if view['distance']<=1.62 and abs(h-view['height'])<.015 and abs(d-view['depth'])<.035:
                            self.verified=True
        if active or len(self.seen)<5 or self.reason:return
        trigger=max(1.08,v*self.horizon(v)+.008*self.g[2])
        dx=self.motion(0)-pos
        if dx<=trigger or self.motion(.02)-pos-.02*v<trigger-.045:
            if not self.verified:self.reason='unverified'
            elif dx<trigger-.047:self.reason='late'
            elif abs(v-self.goal)>.105:self.reason='speed'
            elif up<.997:self.reason='tilt'
            elif abs(yaw)>.045:self.reason='heading'
            else:
                self.start=self.tick
                self.phase=self.shift=self.updates=0
                self.origin=pos
                self.events.append(dict(t=(self.tick-1)*.02,speed=v,dist=dx,velocity=self.velocity,
                                        plan=self.motion(.56)-pos,stages={},updates=0))

    def advance_phase(self,pos,v,q,rate,pitch,gyro):
        # Bounded adjustment to the pre-load duration. Keep the inherited
        # push-off, motor slew, recovery and landing constraints unchanged.
        c=self.k[28:]
        self.adjust=math.tanh(c[0]+c[1]*self.velocity*3+c[2]*self.relief+c[3]*(self.goal-2.1)*5)
        self.g[4]=self.preload+4.5*self.adjust
        return super().advance_phase(pos,v,q,rate,pitch,gyro)
