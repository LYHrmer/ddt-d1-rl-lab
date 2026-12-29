"""Pivot. The controller sees only causal sensor histories and its own outputs."""
import math
import numpy as np
from .span_policy import Span
from .flux_policy import clip
from .pivot_value import unpack,step,approach,critic,NH


class Pivot(Span):
    def __init__(self,net,goal,mode='pivot'):
        super().__init__(net,goal)
        self.variant_p=mode
        self.extra=net['pivot']
        self.model_p=unpack(self.extra['w'])
        self.latent=np.zeros(NH)
        self.effects=[]
        self.fresh=[]
        self.motor=np.zeros(8)
        self.choice=0
        self.stop_trace=[]
        self.risk_distance=0.
        self.risk_rate=0.
        self.previous_gate=0.
        self.prefix=None
        self.interval=None
        self.anchor=None
        self.advantage=None
        self.decision_log=[]

    def plan(self,stage,now):
        super().plan(stage,now)
        p=self.plans[-1]
        if self.option==6:self.option=max(range(6),key=lambda j:p['pred'][j][-1])
        if stage!='approach':return
        samples=self.bank[-4:]
        h=sum(e[2] for e in samples)/len(samples)
        d=sum(e[3] for e in samples)/len(samples)
        z=[1.,p['x'][25]/4.,max(0.,(h-.135)*16),max(0.,(d-.190)*16)]
        q=approach(self.extra['brake'],z)
        if self.variant_p=='rule':
            index=2 if p['x'][25]>=2 else 0
        else:
            index=int(np.argmax(q[:2 if self.variant_p=='no_brake' else 3]))
        self.choice=index
        self.risk_distance=p['x'][20]
        self.risk_rate=p['x'][21]
        if index==2:self.option=6
        elif index==1:self.option=5
        self.effects.append(dict(tick=self.tick+1,stage='brake',x=z,q=q.tolist(),index=index,
             gate=float(index!=0),u=[0.]*8,option=self.option,visible=True))

    def brake(self,v,gyro,rot):
        # Once vetoed, motion cannot be re-armed. Hard-guard braking is
        # unmodified. Forecast stops still update from IMU and wheel speed.
        if self.reason!='forecast' or 'stopping' not in self.extra or self.variant_p in ('fixed_ramp','rule'):
            return super().brake(v,gyro,rot)
        if not self.braking:self.stop_speed=max(0.,v)
        self.braking+=1
        self.veto=True
        self.stage='brake'
        after=bool(self.events)
        z=[1.,float(after),clip(v*.5),clip(-rot[6]*8.),clip(gyro[1]*.62),
           clip((self.stop_speed-v)*4.),clip((self.risk_distance-2.)*1.4),clip(self.risk_rate*2)]
        m,n=np.tanh(np.asarray(self.extra['stopping'])@np.asarray(z))
        decel=float((.080+.026*m) if after else (.158+.052*m))
        self.stop_speed=max(0.,min(self.stop_speed,v+.09)-decel)
        u=max(0.,13.79*self.stop_speed+clip(5*(self.stop_speed-v),1.5))
        fade=max(0.,min(1.,(40-self.braking)/12))
        lean=float(clip(rot[6]+fade*(.052*n-(.085 if after else 0.)*gyro[1]),.17 if after else .14))
        legs=np.zeros((4,3))
        legs[:,1]=lean
        self.stop_trace.append([self.tick,decel,lean,u])
        return np.array([0.,0.,u,0.,0.,u]),legs,0.

    def sense(self,view,pos,yaw,up):
        # Keep a second timestamped optical track through landing. At release
        # transfer up to four valid measurements. Fresh close verification,
        # velocity, attitude, innovation and landing guards remain in Keel.
        if self.variant_p=='no_preview':return
        f=self.phase
        if self.start is not None and f>=26 and view and 1.22<view['distance']<2.8:
            if (view['landing']=='clear' and .025<=view['height']<=.135 and view['depth']<=.19
                and up>=.997 and abs(yaw)<=.045):
                x=pos+math.cos(yaw)*view['distance']
                if self.fresh:
                    k,y,_,_=self.fresh[-1]
                    dt=(self.tick-k)*.02
                    speed=0.
                    if len(self.fresh)>=2:
                        m,p,_,_=self.fresh[-2]
                        speed=clip((y-p)/(.02*(k-m)),.85)
                    if dt>.18 or abs(x-y-speed*dt)>.04:self.fresh=[]
                self.fresh=(self.fresh+[(self.tick,x,view['height'],view['depth'])])[-4:]
        if self.start is None and self.fresh:
            if len(self.fresh)>len(self.preview) and self.tick-self.fresh[-1][0]<=6:
                self.preview=list(self.fresh)
            self.fresh=[]

    def features(self,pos,v,stage):
        # A state vector is updated every 20 ms, including the samples between
        # depth frames. The two velocities below refer to different tracks.
        now=self.history[-1]
        f=self.phase
        b=self.bank
        optical=[0.]*8
        if b and not (self.variant_p=='no_preview' and self.events):
            k,p,h,d,clear=b[-1]
            age=(self.tick-k)*.02
            dv=clip((p-b[0][1])/(.02*max(1,k-b[0][0])))
            optical=[1.,min(1.,age*7),clip((p-pos-2.)*.8),dv,clip((h-.1)*21),
                     clip((d-.11)*12),float(clear),len(b)/12.]
        e=self.events[-1] if self.events else None
        gaps=[.06,.06,.08,.08]
        if e and 'decision' in e:
            p=e['decision']
            gaps=p['pred'][p['index']][:4]
        z=[1.,float(stage=='load'),float(stage=='flight'),float(stage=='recover'),float(stage=='approach'),
           (self.goal-2.1)*4,(self.goal-v)*7,now[1]*7,now[4]*.36,now[2]*22,now[5]*2,
           now[0]*10,now[3]*.47,now[7]*6,self.lateral[0]*8,
           self.velocity*2,self.acc*.61,self.shift*8,self.relief,
           *[(g-.047)*20 for g in gaps],*optical,
           max(0.,f)/36.,self.memory[2],self.memory[3],
           (now[10]-now[18])*4,self.previous_gate]
        return [float(clip(t,1.5)) for t in z]

    def correct(self,pos,v,stage):
        x=self.features(pos,v,stage)
        self.latent,y=step(self.model_p,x,self.latent,self.variant_p)
        # The intervention horizon ends at the first observed handoff or
        # at the next load. No obstacle identity or true arrival time is used.
        switched=(stage in ('recover','approach') and bool(x[23]))
        if self.interval is None or (self.interval=='first' and switched):
            self.interval='next' if switched else 'first'
            self.anchor=self.tick
            context=x+self.latent.tolist()
            self.advantage=(critic(self.extra['critic'],context) if 'critic' in self.extra else None)
            self.decision_log.append(dict(tick=self.tick,kind=self.interval,x=context,adv=self.advantage))
        margin=float(y[0])-self.extra['threshold']
        gate=clip(max(0.,margin)*2.)
        if self.variant_p=='branch':
            which,action=self.extra['force']
            if self.prefix is None and self.interval==which:
                self.prefix=(self.tick,x,len(self.events),self.anchor,self.latent.tolist(),self.advantage)
        if self.advantage is not None and self.variant_p!='no_critic':
            gate*=clip(max(0.,(self.advantage-self.extra['cut'])*8.))
        if self.variant_p=='no_gate':gate=1.
        if self.variant_p=='hold' or (self.variant_p=='no_recovery' and stage in ('recover','approach')):
            gate=0.
        if self.variant_p=='no_load' and stage in ('load','flight'):gate=0.
        if self.variant_p=='branch' and self.prefix and self.anchor==self.prefix[3]:
            if action==0:gate=0.
            if action==1:gate=clip(max(0.,margin)*2.)
        self.previous_gate=gate
        f=self.phase
        a=np.tanh(y[1:])
        # Physical units: preload in ticks, thigh F/R and knee F/R radians,
        # wheel F/R and yaw differential in rad/s. All are signed.
        u=np.zeros(8)
        if stage=='load':
            u[0]=1.72*a[0]
        air=max(0.,min(1.,(f-19)/4.,(36.-f)/3.))
        if f>=19 and air:
            u[1:5]=air*a[1:5]*np.array([.06,.08,.15,.21])
            if f<30:u[5:7]=air*a[5:7]*17.
        if f>=29:
            r=min(1.,(f-29.)/5.)
            pitch=r*a[7]
            u[1:3]-=.105*pitch
            u[3]+=.18*pitch
            u[4]-=.18*pitch
            u[5:7]+=3.6*pitch
        if f>=36 or f<0:
            u[5:7]+=a[8]*2.2
            u[7]=a[9]*1.4
        if self.variant_p=="no_trim" and 19<=f<29:u[5:7]=0.
        u*=gate
        self.motor=u
        self.effects.append(dict(tick=self.tick,stage=stage,x=x,gate=gate,margin=margin,u=u.tolist(),
                                 visible=bool(x[23]),adv=self.advantage,anchor=self.anchor))

    def observe(self,view,pos,v,yaw,up):
        self.motor=np.zeros(8)
        self.sense(view,pos,yaw,up)
        super().observe(view,pos,v,yaw,up)
        if self.reason:return
        f=self.phase
        if self.start is None:
            if self.events and self.bank:self.correct(pos,v,'approach')
        elif self.tick==self.start:
            self.previous_gate=0.
            self.interval=None
            self.choice=0
        elif self.tick-self.start>=8:
            if f<13:
                self.correct(pos,v,'load')
                self.preload+=self.motor[0]/.22
            elif f>=19:self.correct(pos,v,'flight' if f<31 else 'recover')

    def update(self,view,pos,v,rot,gyro,q,rate):
        a,legs,steer=super().update(view,pos,v,rot,gyro,q,rate)
        if not self.veto:
            u=self.motor
            legs[:2,1]+=u[1];legs[2:,1]+=u[2]
            legs[:2,2]+=u[3];legs[2:,2]+=u[4]
            a[2]+=u[5];a[5]+=u[6]
            steer=clip(steer+u[7],4.)
        return a,legs,steer
