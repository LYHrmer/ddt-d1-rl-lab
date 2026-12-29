"""Action contrasts on measured prefixes. No simulator, scenario or scoring imports."""
import math
from .span_policy import Span
from .flux_policy import clip

# Preload lead in nominal ticks, rear/front thigh & knee, wheel trim, release phase.
OPTIONS=[
    (0.,0.,0.,0.,0.,0.,0.),
    (0.,0.,0.,0.,0.,-10.,34.),
    (.88,.006,-.045,-.012,-.015,-8.,36.),
    (1.72,.018,-.12,-.012,-.016,-8.,37.),
    (-.74,.008,-.04,0.,-.018,-8.,36.),
    (.05,.035,-.245,-.01,-.03,-7.,38.),
    (.30,-.057,-.185,.012,-.018,-8.,36.)]


def residual(f,a,legs,option):
    _,sr,kr,sf,kf,trim,end=option
    if 21<=f<end:
        gate=min(1.,(f-21)/5.,(end-f)/4.)
        legs[2:,1]+=sr*gate
        legs[2:,2]+=kr*gate
        legs[:2,1]+=sf*gate
        legs[:2,2]+=kf*gate
        if f<31:a[2::3]+=trim*gate


class Lever(Span):
    def __init__(self,net,goal,mode='lever'):
        super().__init__(net,goal)
        self.extra=net['lever']
        self.variation=mode
        self.effects=[]
        self.modify=0
        self.matched=False
        if mode not in ('branch','rule','constant'):
            from .lever_value import unpack
            self.decoders=unpack(self.extra)

    def decide(self,x,stage,tick):
        if self.variation=='branch':
            anchor,index=self.extra
            target='load' if stage=='load' else 'next' if self.events else 'approach'
            if self.matched or anchor!=target:return 0
            self.matched=True
            decision=dict(index=index)
        elif self.variation in ('rule','constant'):
            from .lever_rules import pick
            decision=dict(index=pick(self.extra,x,stage,self.variation))
        else:
            from .lever_value import choose
            decision=choose(self.decoders,self.extra,x,stage,self.variation)
        self.effects.append(dict(tick=tick,stage=stage,x=x,**decision))
        return decision['index']

    def plan(self,stage,now):
        # Keep Span forecasts as an explicit reference. Only the new brake
        # planner can request a discretionary stop. Hardware guards stay on.
        super().plan(stage,now)
        proposal=self.plans[-1]
        if self.option==6:
            self.option=max(range(6),key=lambda i:proposal['pred'][i][-1])
        if stage!='approach':return
        k=self.tick+1
        samples=self.bank[-4:]
        h=[b[2] for b in samples]
        d=[b[3] for b in samples]
        x=[self.goal,now[6],now[1],now[4],abs(now[0]),proposal['x'][20],proposal['x'][21],
           min(h),max(h),sum(h)/len(h),min(d),max(d),sum(d)/len(d),h[-1],d[-1],
           proposal['x'][25],len(samples),float(bool(self.events)),float(proposal['index']==6),
           float(samples[-1][4])]
        action=self.decide(list(map(float,x)),'brake',k)
        if action==1:self.option=5
        if action==2:self.option=6
        if self.effects and self.effects[-1]['tick']==k and self.effects[-1]['stage']=='brake':
            self.effects[-1]['option']=self.option

    def observe(self,view,pos,v,yaw,up):
        super().observe(view,pos,v,yaw,up)
        if self.start is None or self.reason:return
        age=self.tick-self.start
        if age==0:self.modify=0
        if age==8:
            event=self.events[-1]
            z=event['decision']
            h,d=self.seen[-1]
            early=event['early']['pred'][event['early']['index']]
            # Fresh optical and proprioceptive state and existing estimates.
            # No part of the second rail is assumed visible here.
            x=[*self.inputs(pos,v),*z['pred'][z['index']],early[0],early[1],early[3],
               self.phase,self.shift,self.goal,v,self.velocity,self.acc,
               self.motion(.38)-pos-.38*v,self.motion(.60)-pos-.60*v,
               pos-self.origin,h,d,float(self.updates),float(self.pick)]
            self.modify=self.decide(list(map(float,x)),'load',self.tick)
        if age>=8 and self.phase<13:
            self.preload+=OPTIONS[self.modify][0]/.22

    def update(self,view,pos,v,rot,gyro,q,rate):
        a,legs,steer=super().update(view,pos,v,rot,gyro,q,rate)
        if self.modify and not self.veto:residual(self.phase,a,legs,OPTIONS[self.modify])
        return a,legs,steer
