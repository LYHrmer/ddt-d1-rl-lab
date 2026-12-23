"""Learn bounded stance and swing corrections using the local surface and IMU."""
import numpy as np
from .curriculum_policy import GridControl

VERSION = 'D1-balance-v1'
LOW,HIGH = 3,3+5*6
SIZE = HIGH+12


def save(target,source,w):
    with np.load(source,allow_pickle=False) as data:
        np.savez(target,**dict(data),balance=validate(w),balance_version=VERSION)


def validate(w):
    if w.shape!=(SIZE,) or not np.isfinite(w).all():
        raise ValueError('Invalid stance policy')
    return w


class Balance(GridControl):
    def __init__(self,w,version,b,tag=VERSION,*,embedded=None):
        if tag!=VERSION:
            raise ValueError('Unsupported stance checkpoint')
        super().__init__(w,version,embedded=embedded)
        self.set_balance(b)
        self.arcs = []
        self.ref = self.exposure = 0.
        self.imu = (0.,0.)
        self.changed = False

    def set_balance(self,b):
        self.damping = validate(b)[:LOW]
        self.lift = b[LOW:HIGH].reshape(5,6)
        self.stance = b[HIGH:].reshape(3,4)

    def sense(self,body):
        self.imu = -float(body[3])/3.7,-float(body[4])

    def adapt(self,terrain,d,x,u,rise,a):
        self.changed = True
        # Learn how much to retain from the previous gait at moderate heights.
        t = np.clip((.070-rise)/.011,0.,1.)
        gate = .5+.5*np.tanh(self.damping@[1.,x[1],x[2]])
        a = a*(1.-gate*t)
        high = np.clip((rise-.070)/.009,0.,1.)*u
        if high:
            b = high*np.tanh(self.lift@x[:6])
            a[:2] += [.83*b[0],.68*b[1]]
            self.arcs.append((terrain.travel+d,b[2:]))
        return a

    def drive(self,terrain,cmd,speed,action):
        action = super().drive(terrain,cmd,speed,action)
        for pos,(hip,calf,drive) in self.arcs:
            d = pos-terrain.travel
            # A smooth command through preparation and swing, including when
            # the old trajectory has saturated its retraction amplitude.
            pulse = max(0.,1.-abs(d-.285)/.115)
            if pulse:
                action[0] = np.clip(action[0]+pulse*.13*hip,-.25,.25)
                action[1] = np.clip(action[1]+pulse*.18*calf,-.40,.40)
            phase = max(0.,1.-abs(d-.025)/.22)
            if phase:
                action[2::3] = np.clip(action[2::3]+2.5*phase*drive,-5.,5.)
        # Allow a brief loss of the grade estimate through the blind zone.
        grade,rough,skew = terrain.road
        fresh = terrain.scan_tick>=0 and terrain.last_tick-terrain.scan_tick<=15
        visibility = max((abs(grade)-.205)/.115,(rough-.005)/.003,(skew-.022)/.020)
        self.exposure = max(0.,self.exposure-.04,min(1.,visibility) if fresh and not self.near else 0.)
        if self.exposure or self.ref:
            self.changed = True
            tilt,rate = self.imu
            g = np.clip(tilt,-1.,1.)
            u = self.exposure*np.clip((abs(g)-.07)/.4,0.,1.)
            self.ref += np.clip(g*u-self.ref,-.08,.08)
            x = np.array([self.ref,u*np.clip(cmd-speed,-.35,.35),u*np.clip(rate,-1.,1.),
                          self.exposure*np.clip(grade/.4,-1.,1.)])
            front,rear,wheel = self.stance@x
            action[::3] = np.clip(action[::3]+[front,rear],-.25,.25)
            action[2::3] = np.clip(action[2::3]+20.*wheel,-12.,12.)
        return action
