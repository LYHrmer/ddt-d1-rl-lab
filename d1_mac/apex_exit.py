"""Learn a sensor-space handoff region from nominal policy exits."""
import numpy as np
from .apex_policy import Apex

def posture(x):
    # Absolute and relative pose, rates and observed intercept only.
    return np.r_[x[1:6],x[9:11],x[12:]]

class Handoff(Apex):
    def __init__(self,net,goal,mode='handoff'):
        super().__init__(net,goal,mode)
        self.terminal=self.apex['terminal']
        self.mu=np.asarray(self.terminal['mu'])
        self.scale=np.asarray(self.terminal['scale'])

    def motor(self,x):
        u=super().motor(x)
        if u is None:return None
        z=(posture(x)-self.mu)*self.scale
        distance=float(np.sqrt(np.mean(z*z)))
        # The clock is accessible only to the explicit fixed-time control.
        end=(self.tick-self.start>=self.terminal['median'] if self.arm=='timeout_exit'
             else distance<self.terminal['radius'])
        if not end:return u
        self.events[-1].update(duration=self.tick-self.start,updates=self.updates,handoff=distance)
        self.reset()
        self.track=[]
        self.velocity=self.acc=self.shift=0.
        self.phase=-1.
        return None
