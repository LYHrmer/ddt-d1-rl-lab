"""Causal implementation of a continuous incremental actuator interface."""
import numpy as np
from .nova_policy import Nova
from .kite_input import SCALE

AMPLITUDE=np.array([.055,.074,.18,.20,.115,.18])
LEAD=.027
EXIT=1.7

class Interface(Nova):
    def __init__(self,net,goal,mode='echo'):
        super().__init__(net,goal,mode)
        centre=np.array([0,0,13.79*goal+.4]*2)
        limit=np.array([.25,.4,34.]*2)
        self.low=(-limit-centre)/SCALE
        self.high=(limit-centre)/SCALE
        self.residual=np.zeros(9)
        self.raw=None
        self.prior=None
        self.monitor=None

    def decide(self,x,v,yaw,up):
        self.raw=x
        self.prior=None
        self.residual=self.policy(x)
        intercept=self.entry[0]
        term=self.intercept
        self.entry[0]+=LEAD*self.residual[0]
        self.intercept+=EXIT*self.residual[1]
        super().decide(x,v,yaw,up)
        self.entry[0]=intercept
        self.intercept=term
        if self.start==self.tick:
            self.events[-1]['extra']=float(LEAD*self.residual[0])

    def motor(self,x):
        # The clocked ablation is implemented separately. The deployed policy
        # has no option index, timing table or dependence on elapsed phase.
        prior=super().motor(x)
        if prior is None:
            self.finished()
            return None
        self.prior=prior
        u=self.compose(prior,x)
        projected=np.clip(u,self.low,self.high)
        if self.monitor:self.monitor(self,projected,x)
        return projected

    def compose(self,prior,x):
        # Three independent channels on each axle and one learned slew coefficient.
        return prior+AMPLITUDE*self.residual[2:8]+.32*self.residual[8]*(self.last-prior)

    def finished(self):pass
