"""Second-stage learned lateral feedback active through cruise and jumps."""
import math
import numpy as np
from .pulse_policy import Actor


class Balance(Actor):
    def __init__(self,w,goal,mode):
        super().__init__(w['motor'],goal,mode)
        self.gain=np.asarray(w['balance']).reshape(2,3,6)

    def update(self,view,pos,v,rot,gyro,q,rate):
        delta,legs,steer=super().update(view,pos,v,rot,gyro,q,rate)
        if self.veto or self.mode in ('motor','blind'):
            return delta,legs,steer
        y,vy=self.lateral
        gain=self.gain[int(self.phase>=0)]
        features=np.clip([y*8,vy*7,rot[3]*25,gyro[2]*4,rot[7]*15,
                          self.com[1]*20 if self.mode!='no_com' else 0],-1.5,1.5)
        ds,hip,lean=np.tanh(gain@features)
        legs[:,0]+=.04*hip
        legs[:,2]+=.045*lean*np.array([-1,1,-1,1])
        return delta,legs,max(-4.,min(4.,steer+3.4*ds))
