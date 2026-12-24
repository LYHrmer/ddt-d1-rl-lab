"""Predictive load transfer and body recovery over a frozen Tempo controller."""
from functools import lru_cache
import json
import os
import math
from pathlib import Path

import numpy as np

from .quad_policy import clip
from .tempo_policy import Tempo

FILE = Path(os.environ.get('D1_SUPPORT_POLICY', Path(__file__).parent/'results/support/policy.json'))
VERSION = 'D1-support-v1'

KEYS = ('unwind','rate','pitch','transfer','hip','catch','steer','drive','rear','bias')
LOW = np.array([-1.,-1.2,-1.5,-.23,-.18,-.16,-6.,-3.5,-.16,-3.])
HIGH = np.array([1.,1.2,1.5,.23,.18,.16,6.,3.5,.16,3.])
STD = np.array([.42,.4,.65,.09,.07,.08,2.4,1.45,.08,1.3])
INIT = np.array([.24,.14,.48,.024,0.,.025,.45,.4,.01,-.35])


def check(weights):
    w = np.asarray(weights, float)
    if w.shape!=INIT.shape or not (np.isfinite(w) & (w>=LOW) & (w<=HIGH)).all():
        raise ValueError('Invalid Support parameters')
    return w


def save(path, weights):
    path.parent.mkdir(exist_ok=True, parents=True)
    spec = dict(version=VERSION, parameters=dict(zip(KEYS,check(weights).tolist(),strict=True)))
    path.write_text(json.dumps(spec, indent=2, allow_nan=False)+'\n')


@lru_cache(maxsize=4)
def load(path=FILE):
    obj = json.loads(path.read_bytes())
    if obj.get('version')!=VERSION or set(obj.get('parameters',{}))!=set(KEYS):
        raise ValueError('Wrong Support policy')
    return check([obj['parameters'][k] for k in KEYS])


class Support(Tempo):
    def __init__(self, weights=None, *, feedback=True):
        self.gains = tuple(map(float,load() if weights is None else check(weights)))
        super().__init__(feedback=feedback)

    def reset(self):
        super().reset()
        self.risk = self.peak = self.phase = 0.
        self.support_cmd = [0.]*4

    def step(self, depth, rot, gyro, speed, cmd, delta, velocity):
        legs, d, turn = super().step(depth,rot,gyro,speed,cmd,delta,velocity)
        yaw = math.remainder(math.atan2(rot[1,0],rot[0,0])-self.heading,math.tau)
        pitch = math.atan2(-rot[2,0],math.hypot(rot[2,1],rot[2,2]))
        rate = float(gyro[1])
        projected = yaw+.14*float(gyro[2])
        nose = pitch+.08*rate
        # Project body rotation through the next few control cycles. A
        # forward load surge reduces the margin before the rear loses contact.
        balance = clip(self.load+.4*self.support_trend,1.)
        self.risk = abs(projected)+.8*max(0.,nose)+.045*max(0.,balance)
        self.peak = max(self.peak,self.risk)
        # Require both projected nose-down rotation and rising front
        # support. An isolated turn should leave the learned gait alone.
        urgency = min(1.,(self.risk-.23)/.065,(nose-.074)/.04,(balance-.20)/.48)
        self.phase = max(.92*self.phase,urgency)
        if self.phase<1e-4:
            self.phase = 0.
            return legs,d,turn
        w = self.gains
        a = self.phase
        for j in range(4):
            rear,side = divmod(j,2)
            sign = 2*rear-1
            cross = (1-2*side)*clip(projected*6.,1.)
            # Limit the landing rate and distribute support diagonally.
            shift = sign*(w[2]*nose+w[3]*balance)
            if rear:
                shift += w[8]+w[5]*cross
            else:
                shift += w[0]*max(0.,self.flex[j]) + w[1]*cross*.16
            self.support_cmd[j] += clip(a*clip(shift,.22)-self.support_cmd[j],.055)
            lift = self.support_cmd[j]
            legs[j,2] = clip(legs[j,2]-lift,.4)
            legs[j,1] = clip(legs[j,1]+lift*self.w[6+rear]+a*w[4]*cross,.25)
        for axle,k in enumerate((2,5)):
            update = a*(w[7]+(1-2*axle)*balance*w[9])
            changed = clip(d[k]+update,5.)
            self.assist[axle] += float(changed-d[k])
            d[k] = changed
        return legs,d,clip(turn-a*w[6]*clip(6.*projected,1.),5.)
