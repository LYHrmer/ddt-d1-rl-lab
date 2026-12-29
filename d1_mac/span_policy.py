"""Causal multi-stage control on the frozen Prism jump controller."""
import math
import numpy as np
from .prism_policy import Prism,clip
from .span_value import unpack,policy
from .span_rules import rule

# Front/rear sweep and flexion, air trim, landing compliance, wheel feedback,
# approach target offset. Motor and attitude limits stay in the legacy stack.
OPTIONS=[
 (0.,0.,0.,0.,0.,0.,0.,0.),
 (0.,0.,0.,0.,-4.,.36,1.,0.),
 (.016,-.034,-.020,-.054,-3.,.52,1.3,-.045),
 (-.014,.053,-.024,-.032,-4.,.62,1.6,.025),
 (.020,.016,-.028,-.044,-6.,.43,1.4,-.075),
 (0.,0.,0.,0.,-2.,.65,1.9,-.115),
 (0.,0.,0.,0.,-2.,.65,1.9,-.115)]
STOP=len(OPTIONS)-1


def sensors(v,rot,gyro,q,rate,lateral):
    x=[math.atan2(rot[7],rot[8]),math.asin(clip(-rot[6])),math.atan2(rot[3],rot[0]),
       *gyro,v,lateral[1]]
    for i in range(0,16,4):x.extend([*q[i:i+3],rate[i+3]])
    return list(map(float,x))


class Span(Prism):
    def __init__(self,net,goal,mode='span'):
        super().__init__(net,goal)
        self.span=net['span']
        self.arm_span=mode
        self.bundle=unpack(self.span) if mode not in ('collect','rule','fixed') else None
        self.relief=0.
        self.plans=[]
        self.bank=[]
        self.air=self.land=False
        self.option=0
        self.last=-99
        self.history=[]

    def brake(self,v,gyro,rot):
        # The measured hazard guard and ordinary first approach keep the
        # original emergency stop. A learned stop after a jump uses a gentler
        # wheel ramp and rate damping that fades out before settling.
        if self.reason!='forecast' or not self.events:
            return super().brake(v,gyro,rot)
        if not self.braking:self.stop_speed=max(0.,v)
        self.braking+=1
        self.veto=True
        self.stage='brake'
        self.stop_speed=max(0.,min(self.stop_speed,v+.09)-.065)
        u=max(0.,13.79*self.stop_speed+clip(5*(self.stop_speed-v),1.5))
        legs=np.zeros((4,3))
        legs[:,1]=clip(rot[6]-.085*gyro[1]*max(0.,min(1.,(35-self.braking)/12)),.17)
        return np.array([0.,0.,u,0.,0.,u]),legs,0.

    def horizon(self,v):
        h=super().horizon(v)
        if self.verified and self.arm_span!='no_lead':
            # Predict crossing the optical trigger between control ticks.
            x=self.motion(0)-self.position
            d=x-(h*v+.008*self.g[2])
            if 0.<d<.013 and self.motion(.02)-self.position-.02*v<h*v+.008*self.g[2]-.030:
                h+=(d+.0001)/max(v,1.)
        return h

    def context(self,stage,now):
        b=self.bank
        age=(self.tick+1-b[-1][0])*.02 if b else 1.
        if b:
            k,x,h,d,clear=b[-1]
            dx=x-self.distance
            dv=clip((x-b[0][1])/(.02*max(1,k-b[0][0])),1.)
        else:dx=dv=h=d=clear=0.
        high=sum(a[2]>.135 or a[3]>.19 for a in b[-4:])
        x=[float(stage==k) for k in ('air','land','approach')]
        x.extend([self.goal,self.phase,self.shift,self.velocity,self.acc,self.relief,float(self.pick),
                  *self.memory,*self.support,self.lateral[0],age,dx,dv,h,d,float(clear),high,len(b)])
        x.extend(now)
        old=self.history[-6] if len(self.history)>=6 else now
        x.extend(old)
        x.extend(self.airinput)
        return list(map(float,x))

    def select(self,x,stage):
        if self.arm_span in ('rule','fixed'):
            return dict(index=rule(self.span,x,stage))
        return policy(self.span,self.bundle,x,self.arm_span)

    def plan(self,stage,now):
        if self.arm_span=='late' and stage!='approach':return
        if self.arm_span=='no_air' and stage=='air':return
        x=self.context(stage,now)
        if self.arm_span=='collect':
            event,option=self.span
            key='next' if stage=='approach' and self.events else stage
            if self.plans or key!=event:return
            z=dict(index=option)
        else:
            z=self.select(x,stage)
        self.last=self.tick+1
        self.option=z['index']
        self.plans.append(dict(tick=self.last,stage=stage,x=x,**z))

    def update(self,view,pos,v,rot,gyro,q,rate):
        self.distance=pos
        f=self.phase
        now=sensors(v,rot,gyro,q,rate,self.lateral)
        self.history=(self.history+[now])[-8:]
        if not self.tick:self.airinput=[0.]*12
        if self.reason:return super().update(view,pos,v,rot,gyro,q,rate)
        if (f<0 or f>=21) and view and 1.65<view['distance']<3.62:
            k=self.tick+1
            x=pos+view['front']*math.cos(now[2])
            if self.bank and (k-self.bank[-1][0]>12 or abs(x-self.bank[-1][1])>.18):self.bank=[]
            self.bank=(self.bank+[(k,x,view['height'],view['depth'],view['landing']=='clear')])[-12:]
        if self.bank and self.tick+1-self.bank[-1][0]>12:self.bank=[]
        if f>=21 and not self.air:
            self.air=True
            self.plan('air',now)
        elif f>=34 and not self.land:
            self.land=True
            self.plan('land',now)
        elif (f<0 or f>=41) and self.bank and self.tick+1-self.last>=8 and view and 1.68<view['distance']<3.05 and len(self.bank)>=2:
            self.plan('approach',now)
        if self.option==STOP and (f<0 or f>=41):
            self.reason='forecast'
        a,legs,steer=super().update(view,pos,v,rot,gyro,q,rate)
        if self.veto:return a,legs,steer
        f=self.phase
        if f==0:
            self.option=0
            self.air=self.land=False
            self.bank=[]
        if self.start is not None and self.tick-self.start==8:
            z=self.events[-1]['decision']
            r=z['pred'][z['index']]
            self.airinput=r[:11]+[r[15]]
        if not self.option:return a,legs,steer
        sf,sr,kf,kr,trim,soft,gain,offset=OPTIONS[self.option]
        if 21<=f<35:
            env=min(1.,(f-21.)/3.,(35.-f)/3.)
            for j in range(2):
                legs[2*j:2*j+2,1]+=env*(sf,sr)[j]
                legs[2*j:2*j+2,2]+=env*(kf,kr)[j]
            if f<31:a[2::3]+=trim*env
        if f>=34:
            # Blend the post-impact command towards neutral joint angles
            # as pitch rate decays. Original measured release guard is intact.
            beta=soft*min(1.,(f-34.)/8.)
            legs[:,1:]*=1.-beta
            a[2::3]+=gain*clip(6.*(self.goal-v),1.5)
            if f>=41:
                a[2::3]=(1.-soft)*a[2::3]+soft*(13.79*self.goal+.4+clip(12*(self.goal-v),2.))
        elif f<0:
            taper=clip((self.bank[-1][1]-pos-1.33)*1.6) if self.bank else 0.
            dv=offset*max(0.,taper)
            a[2::3]+=13.79*dv+gain*clip((self.goal+dv-v)*7.,1.1)
        return a,legs,steer
