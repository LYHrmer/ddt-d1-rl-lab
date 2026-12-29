"""Sensor-only action head and latched active stop. No plant or scorer imports."""
import math
from pathlib import Path
import numpy as np
from .flux_policy import Flux,clip
from .pulse_policy import EDGES,SCALE

ROOT=Path(__file__).parent/'results/axis'
SIZE=48


class Axis(Flux):
    def __init__(self,net,goal,mode='axis'):
        super().__init__(net,goal,mode)
        self.head=np.asarray(net['axis'],dtype=float).reshape(2,3,8)
        self.offsets=np.zeros(2)
        self.axles=np.full(2,-1.)
        self.braking=0

    def advance_phase(self,pos,v,q,rate,pitch,gyro):
        if self.mode=='clock':
            self.phase=self.tick-self.start
            return self.phase>=50
        return super().advance_phase(pos,v,q,rate,pitch,gyro)

    def horizon(self,v):
        t=super().horizon(v)
        if self.mode=='clock':
            # Constant-velocity intercept and tuned lead, fixed 50-tick gait.
            a,b,c=self.head[0,0,2:5]
            t+=(.022*a-(.49+.12*b)*self.velocity-.095*self.acc+.02*c*self.relief)/max(1.,v)
        return t

    def brake(self,v,gyro,rot):
        if not self.braking:
            self.stop_speed=max(0.,v)
        self.braking+=1
        self.veto=True
        self.stage='brake'
        self.stop_speed=max(0.,min(self.stop_speed,v+.09)-.20)
        u=max(0.,13.79*self.stop_speed+clip(5*(self.stop_speed-v),1.5))
        lean=clip(rot[6],.14)
        legs=np.zeros((4,3))
        legs[:,1]=lean
        if self.mode=='zero':u=0.;legs[:]=0.
        return np.array([0.,0.,u,0.,0.,u]),legs,0.

    def update(self,view,pos,v,rot,gyro,q,rate):
        if self.reason:
            self.tick+=1
            return self.brake(v,gyro,rot)
        a,legs,steer=super().update(view,pos,v,rot,gyro,q,rate)
        if self.veto:return self.brake(v,gyro,rot)
        f=self.phase
        self.axles[:]=f
        if f<17 or f>=41 or self.mode=='flux':
            self.offsets[:]=0.
            return a,legs,steer
        # Independent causal time displacement, flexion and sweep. Roll the
        # learned posture bank forward/back continuously around its active bin.
        i=np.searchsorted(EDGES,f+.38,side='right')-1
        w=self.head
        z=[1.,clip(self.velocity*3),clip(self.shift*9),clip((self.goal-2.10)*5),
           clip(-rot[6]*13),clip(gyro[1]*.43),clip(self.memory[2]*2),self.relief]
        if self.mode in ('rule','clock'):
            # Tune a fixed pair of shift, flexion and sweep setpoints, with
            # a linear correction for rail velocity. Same pre-trained motors.
            z[2:]=[0.]*6
        signal=np.tanh(w@z)
        if self.mode=='shared':signal[:]=signal.mean(axis=0)
        scale=.82 if f<22 else min(3.,(f-21)*.72,(41-f)*.7)
        self.offsets=.48*self.offsets+.52*scale*signal[:,0]
        for k in (0,1):
            off=self.offsets[k]
            self.axles[k]+=off
            # A fractional advance from a keyframe mixes in the next target.
            # Keep the unshifted trajectory exactly unchanged at zero residual.
            j=3*k
            ix=slice(j,j+3)
            sign=1 if off>=0 else -1
            dist=abs(off)
            n=math.floor(dist)
            m=np.searchsorted(EDGES,f+.38+sign*n,side='right')-1
            h=np.searchsorted(EDGES,f+.38+sign*(n+1),side='right')-1
            ref=self.ref[m,ix]+(dist-n)*(self.ref[h,ix]-self.ref[m,ix])
            d=(ref-self.ref[i,ix])*SCALE[ix]
            amp=.35 if f<21 else 1.
            d[0]+=.058*amp*signal[k,2]
            d[1]+=.084*amp*signal[k,1]
            a[ix]+=d
            legs[2*k:2*k+2,1:]+=d[:2]
        e=self.events[-1]
        e['maxSplit']=max(e.get('maxSplit',0.),float(abs(self.axles[0]-self.axles[1])))
        for name,level in [('tuck',19),('extend',31),('recover',35)]:
            for k,key in enumerate(('Front','Rear')):
                if self.axles[k]>=level:e.setdefault(name+key,self.tick-self.start)
        return a,legs,steer
