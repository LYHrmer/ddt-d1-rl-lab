"""Cedar deployment controller: causal 50 Hz recurrent full-body feedback."""
import math
import numpy as np
from .prism_policy import Prism
from .span_policy import Span
from .flux_policy import clip
from .pivot_policy import Pivot
from .cedar_value import (LIMIT,RANGE,NH,NY,AMPLITUDE,weights,step,targets,estimate,project)


class Cedar(Span):
    def __init__(self,net,goal,mode='cedar'):
        super().__init__(net,goal)
        self.extra=net['cedar']
        self.mode_c=mode
        self.model_c=weights(self.extra)
        self.pred=np.asarray(self.extra['predict'])
        self.latent=np.zeros(NH)
        self.latest=np.zeros((4,4))
        self.previous_gate=0.
        self.fresh=[]
        self.variant_p='no_preview' if mode=='no_preview' else 'cedar'
        self.effects=[]
        self.stop_trace=[]
        self.locked_gate=None
        self.branch_tick=None
        self.before=None
        self.cue=0.
        self.pre=0.
        self.brake_output=[0.,0.]
        self.noise=None
        self.collect=None

    def observe(self,view,pos,v,yaw,up):
        # Conservative transfer of optical history only. Near verification and
        # the unmodified Keel hard guards remain compulsory.
        Pivot.sense(self,view,pos,yaw,up)
        Prism.observe(self,view,pos,v,yaw,up)
        if self.start is not None and self.phase<13:self.preload+=self.pre/.22

    def horizon(self,v):
        original=super().horizon(v)
        if self.verified:
            # Allow earlier initiation only within the existing verification
            # window. Never evade a pre-existing late, speed or tilt veto.
            dx=self.motion(0)-self.position
            available=max(0.,dx-max(1.08,v*original+.008*self.g[2]))
            return original+min(self.cue,available/max(.1,v))
        return original

    def optics(self,view,pos,yaw):
        f=self.phase
        tick=self.tick+1
        if view and (f<0 or f>=21) and .95<view['distance']<3.62:
            x=pos+view['front']*math.cos(yaw)
            if self.bank and (tick-self.bank[-1][0]>12 or abs(x-self.bank[-1][1])>.18):self.bank=[]
            self.bank=(self.bank+[(tick,x,view['height'],view['depth'],view['landing']=='clear')])[-12:]
        if self.bank and tick-self.bank[-1][0]>12:self.bank=[]
        if not self.bank:return [0.]*11
        k,p,h,d,clear=self.bank[-1]
        age=.02*(tick-k)
        dv=clip((p-self.bank[0][1])/(.02*max(1,k-self.bank[0][0])),.85)
        dx=p-pos+age*dv
        bad=sum(a[2]>.135 or a[3]>.19 for a in self.bank[-4:])
        missing=sum(not a[4] for a in self.bank[-4:])
        return [1.,age*7,dx-2.,(h-.1)*16,(d-.11)*10,dv*1.6,
                float(h>.135 or d>.19),float(not clear),dx,bad*.5,missing*.5]

    def inputs_c(self,z,v,r,g,q,dq,neutral):
        f=self.phase
        roll=math.atan2(r[7],r[8])
        yaw=math.atan2(r[3],r[0])
        pitch=math.asin(clip(-r[6]))
        stage=[float(f<0),float(0<=f<13),float(13<=f<19),float(19<=f<31),
               float(31<=f<35),float(f>=35)]
        x=[1.,*stage,max(0.,f)/40.,(self.goal-2.1)*4,(self.goal-v)*7,
           pitch*8,g[1]*.4,yaw*22,g[2]*2,roll*12,g[0]*.44,
           self.lateral[0]*8,self.lateral[1]*6,self.com[0]*10 if hasattr(self,'com') else 0.,
           self.relief,self.velocity*2,self.acc*.6,self.shift*9]
        if z[0]:
            z[8]=z[8]-(.46+.12*v+v*v/4.55+.47+max(0.,-z[5])*.3)
        x.extend(z)
        x.extend([float(self.verified),self.previous_gate])
        # Joint state and authority after the command delay, front then rear.
        for j in (0,8):
            x.extend([((q[j+1]+q[j+5])*.5-.8)*5,((q[j+2]+q[j+6])*.5+1.5)*3,
                      (dq[j+2]+dq[j+6])*.04,((dq[j+3]+dq[j+7])*.5-self.goal*13.79)*.09])
        room=(self.latest-neutral)/RANGE
        for j in (0,2):
            x.extend([room[j:j+2,i].mean() for i in (1,2,3)])
            x.append((self.latest[j:j+2,2].mean()+.40)*2.5)
        return np.clip(x,-1.5,1.5)

    def brake(self,v,gyro,rot):
        if self.reason!='forecast' or self.mode_c=='fixed_ramp':return super().brake(v,gyro,rot)
        if not self.braking:self.stop_speed=max(0.,v)
        self.braking+=1
        self.veto=True
        self.stage='brake'
        after=bool(self.events)
        decel=(.065 if after else .20)*(1.+.16*self.brake_output[0])
        self.stop_speed=max(0.,min(self.stop_speed,v+.09)-decel)
        u=max(0.,13.79*self.stop_speed+clip(5*(self.stop_speed-v),1.5))
        fade=max(0.,min(1.,(35-self.braking)/12))
        lean=clip(rot[6]+fade*(.036*self.brake_output[1]-(.085 if after else 0.)*gyro[1]),.17 if after else .14)
        legs=np.zeros((4,3));legs[:,1]=lean
        self.stop_trace.append([self.tick,float(decel),float(lean),float(u)])
        return np.array([0.,0.,u,0.,0.,u]),legs,0.

    def update(self,view,pos,v,rot,gyro,q,rate):
        center=estimate(self.pred,q,rate,self.latest)
        yaw=math.atan2(rot[3],rot[0])
        opt=self.optics(view,pos,yaw)
        visible=bool(opt[0])
        x=self.inputs_c(opt,v,rot,gyro,q,rate,center)
        if self.mode_c=='no_preview':x[23:34]=0.
        if self.mode_c=='no_memory':self.latent.fill(0.)
        self.latent,y=step(self.model_c,x,self.latent)
        if self.noise is not None:y+=self.noise(self.tick)
        if self.collect is not None:self.collect(x,y)
        gate=clip(max(0.,float(y[0]))*2.)
        if self.mode_c=='frozen_gate':
            if self.locked_gate is None or self.start is not None and self.tick==self.start:
                self.locked_gate=gate
            gate=self.locked_gate
        if self.mode_c=='open':gate=1.
        if self.mode_c=='hold':gate=0.
        if self.mode_c=='branch':
            if self.branch_tick is None and visible and self.events and (self.phase<0 or self.phase>=21):
                self.branch_tick=self.tick+1
                self.before=[self.branch_tick,x.tolist(),self.latent.tolist()]
            if self.branch_tick is not None and self.tick+1-self.branch_tick<16:
                if self.extra['force']<2:gate=float(self.extra['force'])
        self.cue=.012*gate*max(0.,float(np.tanh(y[1])))
        self.pre=1.05*gate*float(np.tanh(y[2]))
        if self.mode_c=='no_timing':self.cue=self.pre=0.
        self.brake_output=np.tanh(y[13:15])
        # The separate stop choice cannot re-arm a veto and does not replace
        # a hard guard already in force. Soft speed corrections are reversible.
        ready=visible and (self.start is None or self.phase>=41) and len(self.bank)>=2
        decel=max(0.,float(np.tanh(y[11]))) if ready else 0.
        hazard=float(y[12])
        if self.mode_c=='no_brake':decel=0.
        if not self.reason and ready and hazard>0. and self.mode_c!='no_brake':self.reason='forecast'
        if self.reason:gate=0.
        cmd=Prism.update(self,view,pos,v,rot,gyro,q,rate)
        if self.start==self.tick:self.bank=[]
        f=self.phase
        if self.veto:
            gate=0.
            decel=0.
        if self.mode_c=='no_recovery' and (f>=31 or f<0):gate=0.
        if self.mode_c=='no_air' and 0<=f<31:gate=0.
        # The same readout remains active across extension, touchdown, release
        # and subsequent cruise. Only authority scales change during drive.
        amp=AMPLITUDE.copy()
        amp[4:6]=10. if 19<=f<32 else (1.85 if f<0 or f>=35 else 2.8)
        if f<0:amp[:4]*=.22
        if 12<=f<19:amp[:4]*=.38
        levels=gate*np.tanh(y[3:11])
        if self.mode_c=='tied':
            for j in (0,2,4):levels[j:j+2]=levels[j:j+2].mean()
        if self.mode_c=='no_trim' and 19<=f<32:levels[4:6]=0.
        if decel>0:levels[4:6]=np.clip(levels[4:6]-decel,-1.,1.)
        if self.veto or not np.any(levels):
            base=issued=targets(cmd)
            raw=u=np.zeros(8)
        else:
            cmd,base,issued,raw,u=project(cmd,center,levels,amp,self.mode_c=='additive')
        changed=int(np.sum(abs(raw-u)>1.e-5))
        self.previous_gate=gate
        self.latest=issued
        self.effects.append(dict(tick=self.tick,stage=self.stage,gate=gate,visible=visible,
            lead=self.cue,pre=self.pre,index=2 if self.reason=='forecast' else int(decel>0.),
            q=[decel,hazard],u=u.tolist(),raw=raw.tolist(),limited=changed,base=base.tolist(),
            issued=issued.tolist(),neutral=center.tolist()))
        return cmd
