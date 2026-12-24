"""Predictive contact and speed recovery over a frozen Support controller."""
from functools import lru_cache
import json
import os
import math
from pathlib import Path

import numpy as np

from .quad_policy import clip
from .support_policy import Support

FILE = Path(os.environ.get('D1_RANGE_POLICY', Path(__file__).parent/'results/range/policy.json'))
VERSION = 'D1-range-v1'

KEYS = ('swing', 'stance', 'swing_hip', 'stance_hip', 'hind', 'diagonal', 'hind_hip',
        'speed_error', 'transfer', 'steer')
LOW = np.array([-.3,-.24,-.2,-.2,-.22,-.14,-.16,-4.,-3.,-4.])
HIGH = -LOW
STD = np.array([.12,.11,.10,.09,.12,.07,.09,2.,1.3,2.])
INIT = np.array([.10,-.04,.02,0.,.07,-.01,0.,1.,-.45,.35])


def check(weights):
    w = np.asarray(weights, float)
    if w.shape!=INIT.shape or not (np.isfinite(w) & (w>=LOW) & (w<=HIGH)).all():
        raise ValueError('Invalid Range parameters')
    return w


def save(path, weights):
    path.parent.mkdir(exist_ok=True, parents=True)
    spec = dict(version=VERSION, parameters=dict(zip(KEYS,check(weights).tolist(),strict=True)))
    path.write_text(json.dumps(spec, indent=2, allow_nan=False)+'\n')


@lru_cache(maxsize=4)
def load(path=FILE):
    obj = json.loads(path.read_bytes())
    if obj.get('version')!=VERSION or set(obj.get('parameters',{}))!=set(KEYS):
        raise ValueError('Wrong Range policy')
    return check([obj['parameters'][k] for k in KEYS])


class Range(Support):
    def __init__(self, weights=None, *, feedback=True):
        self.adapt = tuple(map(float,load() if weights is None else check(weights)))
        super().__init__(feedback=feedback)

    def reset(self):
        super().reset()
        self.recovery = 0.
        self.sides = [0.,0.]
        self.trim = [0.]*4

    def step(self, depth, rot, gyro, speed, cmd, delta, velocity):
        legs,d,turn = super().step(depth,rot,gyro,speed,cmd,delta,velocity)
        # Forecast the forward pitch at the contact transition. Load and
        # command history decide when to fade out, independent of route ID.
        pitch = math.atan2(-rot[2,0],math.hypot(rot[2,1],rot[2,2]))
        predicted = pitch+.085*float(gyro[1])
        load = clip(self.load+.5*self.support_trend,1.)
        # Diagonally opposed legs can both be flexing before the front
        # touches down. Anticipate the transfer while the rear can still help.
        diagonal = max(min(self.flex[0],self.flex[3]),min(self.flex[1],self.flex[2]))
        need = min(1., (predicted-.112)/.012, (diagonal-.16)/.065,
                   (abs(float(gyro[2]))-.46)/.25, (load+.18)/.32) if self.feedback else 0.
        self.recovery = max(need,.91*self.recovery)
        if self.recovery<1.e-4:
            self.recovery = 0.
            return legs,d,turn
        a = self.recovery
        w = self.adapt
        # Retain which front wheel was swinging, even if it has just landed.
        for j in range(2):
            flex = max(0.,min(1.,(self.flex[j]-.05)*4.))
            self.sides[j] = max(flex,.91*self.sides[j])
        for j in range(4):
            b,side = divmod(j,2)
            u = self.sides[side]
            if b:
                roll = self.sides[1-side]-u
                flex,hip = w[4]+w[5]*roll,w[6]
            else:
                flex = u*w[0]+(1.-u)*w[1]
                hip = u*w[2]+(1.-u)*w[3]
            self.trim[j] += clip(a*flex-self.trim[j],.065)
            legs[j,2] = clip(legs[j,2]-self.trim[j],.4)
            legs[j,1] = clip(legs[j,1]+self.trim[j]*self.w[6+b]+a*hip,.25)
        for b,k in enumerate((2,5)):
            prop = w[7]*clip(cmd-speed,.5)+(1-2*b)*load*w[8]
            result = clip(d[k]+a*prop,5.)
            self.assist[b] += float(result-d[k])
            d[k] = result
        return legs,d,clip(turn-a*w[9]*clip(float(gyro[2]),1.),5.)
