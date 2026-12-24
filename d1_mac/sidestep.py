"""Mirrored lateral pace for flat-ground teleoperation, 50 Hz."""
import math

from .step_env import DT


class SideStep:
    """Lift the left or right pair, sweep the hips, then exchange support."""
    def __init__(self):
        self.phase = self.level = self.direction = 0
        self.swing = False

    def step(self,request):
        sign = (request>0)-(request<0)
        if not self.level:
            if not sign:
                return None
            self.phase,self.direction = 0,sign
        # Set all wheels back down before reversing the direction of travel.
        self.level = min(12,self.level+1) if sign==self.direction else self.level-1
        scale = self.level/12.
        pair = []
        for side in (1,-1):
            angle = self.phase+(math.pi if side!=self.direction else 0.)
            hip = -.045*self.direction*math.cos(angle+.65)*scale
            # Compensate vertical travel of the offset hip pivot. Flexion
            # shortens the swing leg and the thigh keeps it under the body.
            calf = .8*hip*side-.16*max(0.,math.sin(angle))**1.5*scale
            pair.append((hip,-.53*calf,calf))
        self.swing = min(leg[2] for leg in pair)<-.05
        self.phase = (self.phase+2*math.pi*3*DT)%(2*math.pi)
        return pair+pair
