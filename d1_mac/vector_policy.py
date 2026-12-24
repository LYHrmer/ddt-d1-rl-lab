"""Three body-velocity commands, sensed speed and heading, at 50 Hz."""
from functools import lru_cache
import json
import math
import os
from pathlib import Path

FILE = Path(os.environ.get('D1_VECTOR_POLICY',Path(__file__).parent/'results/vector/policy.json'))
VERSION = 'D1-vector-1'
# A mirrored oscillator and wheel residual driven by inertial feedback.
NAMES = ('frequency','sweep','phase','lift','vertical','thigh',
         'forward_gain','side_gain','wheel_bias','sweep_speed','drive_pitch',
         'yaw_hold','yaw_damp','yaw_swing','yaw_drive','yaw_bias','lateral_i','fore_aft_i')
INITIAL = (3.,.045,.65,.16,.8,.53, .36,.55,0.,.004,.0, 3.5,.3,.032,3.5,0.,.5,.7)


def clip(x,limit):
    return max(-limit,min(limit,x))


@lru_cache(maxsize=2)
def read(path=FILE):
    data = json.loads(path.read_text())
    if data['version']!=VERSION or set(data['parameters'])!=set(NAMES):
        raise ValueError('Unknown three-axis gait')
    weights = tuple(data['parameters'][key] for key in NAMES)
    if not all(map(math.isfinite,weights)):
        raise ValueError('Invalid gait weights')
    return weights


class VectorPolicy:
    def __init__(self,weights=None):
        self.w = read() if weights is None else weights
        self.heading = None
        self.phase = self.level = self.direction = self.turn = self.vx = 0.
        self.v = self.y = self.ix = self.iy = self.rate = 0.
        self.active = self.swing = False

    def step(self,vx,vy,omega,forward,lateral,yaw,gyro):
        freq,sweep,shift,lift,vert,thigh,kx,ky,bias,cross,lean,kh,kd,turn_leg,turn_drive,yaw_bias,ki,kix = self.w
        if self.heading is None:
            self.heading = yaw
            if vy<0. or (not vy and omega<0.):
                self.phase = math.pi
        # Slew commands, including braking. Heading is a gyro/attitude
        # reference, independent of terrain coordinates and world position.
        self.turn += clip(omega-self.turn,.045)
        self.vx += clip(vx-self.vx,.052)
        self.direction += clip(vy-self.direction,.018)
        self.heading += self.turn*.02
        err = clip(math.remainder(self.heading-yaw,2.*math.pi),.4)
        self.heading = yaw+err
        self.v += .18*(forward-self.v)
        self.y += .16*(lateral-self.y)
        self.rate += .15*(gyro-self.rate)
        self.ix = clip(self.ix+.02*(self.vx-self.v),.08)
        self.iy = clip(self.iy+.02*(self.direction-self.y),.09)
        turn = self.turn+kh*err+kd*(self.turn-self.rate)
        target = min(1.,abs(self.direction)*10.+abs(self.turn)*3.)
        self.level += clip(target-self.level,1./12.)
        self.active = bool(self.level or self.turn or self.vx or vy or omega)
        moving = self.level
        d = self.direction
        effort = clip(d+ky*(d-self.y)+ki*self.iy,.32)
        forward_target = self.vx+clip(kx*(self.vx-self.v)+kix*self.ix,.15)+moving*bias
        if vx>2.2 and not vy and not omega:
            # The filtered velocity can lag at the end of the acceleration
            # ramp. Bound its residual without bypassing a ramped slowdown.
            forward_target = min(forward_target, max(vx,self.vx))
        motor = 13.79*forward_target+.40*clip(forward_target*20.,1.)
        steer = clip(turn_drive*turn+yaw_bias*d,5.)
        legs = []
        for j in range(4):
            side = 1 if j%2==0 else -1
            front = 1 if j<2 else -1
            a = self.phase+(math.pi if side<0 else 0.)
            span = (sweep+cross*abs(self.vx))*effort/.18+front*turn_leg*turn
            hip = -clip(span,.135)*math.cos(a+shift)*moving
            knee = vert*hip*side-lift*max(0.,math.sin(a))**1.5*moving
            legs.append((hip,-thigh*knee+lean*self.vx*moving,knee))
        self.swing = bool(min(l[2] for l in legs)<-.05)
        self.phase = (self.phase+2*math.pi*freq*.02)%(2*math.pi)
        if not self.active:
            self.__init__(self.w)
            return 0.,0.,None
        return motor/20.,steer,legs
