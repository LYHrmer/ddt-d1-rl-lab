"""Timing and wheel-load residual for nonstationary velocity commands."""
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np

from .quad_policy import clip
from .stride_policy import Stride

FILE = Path(os.environ.get('D1_TEMPO_POLICY', Path(__file__).parent/'results/tempo/policy.json'))
VERSION = 'D1-tempo-v1'
KEYS = ('front', 'rear', 'brake_front', 'brake_rear', 'axle_preview', 'support_trend',
        'hold_front', 'hold_rear', 'torque_split', 'drive')
LOW = np.array([-.035,-.02,-.04,-.03,-.045,-.04,0.,0.,-1.5,-1.4])
HIGH = np.array([.035,.065,.04,.04,.045,.04,.22,.16,1.5,.9])
STD = np.array([.009,.016,.009,.012,.014,.012,.046,.032,.35,.38])
INIT = np.array([-.006,.019,-.003,.008,-.008,.01,.06,.035,.0,-.48])


def check(weights):
    w = np.asarray(weights, float)
    if w.shape!=INIT.shape or not (np.isfinite(w) & (w>=LOW) & (w<=HIGH)).all():
        raise ValueError('Invalid Tempo parameters')
    return w


def save(path, weights):
    path.parent.mkdir(exist_ok=True, parents=True)
    spec = dict(version=VERSION, parameters=dict(zip(KEYS,check(weights).tolist(),strict=True)))
    path.write_text(json.dumps(spec, indent=2, allow_nan=False)+'\n')


@lru_cache(maxsize=4)
def load(path=FILE):
    obj = json.loads(path.read_bytes())
    if obj.get('version')!=VERSION or set(obj.get('parameters',{}))!=set(KEYS):
        raise ValueError('Wrong Tempo policy')
    return check([obj['parameters'][k] for k in KEYS])


class Tempo(Stride):
    def __init__(self, weights=None, *, feedback=True):
        self.tuning = tuple(map(float,load() if weights is None else check(weights)))
        super().__init__(feedback=feedback)

    def reset(self):
        super().reset()
        self.support_trend = self.variation = self.decel = 0.
        self.held = [0.]*4

    def surface(self, rear, side, x, lead):
        if self.variation:
            w = self.tuning
            bias = self.load*w[4]+self.support_trend*w[5]
            lead += self.variation*(w[rear]+(1-2*rear)*bias) + self.decel*w[2+rear]
        return super().surface(rear,side,x,lead)

    def step(self, depth, rot, gyro, speed, cmd, delta, velocity):
        # Longer command memory than Stride, so an approaching second obstacle
        # can still account for braking. No policy receives a route or a clock.
        diff = 0. if self.prev_cmd is None else (self.prev_cmd-cmd)/.2
        self.variation = min(1., .991*self.variation+abs(diff))
        self.decel = clip(.991*self.decel+diff, 1.)
        previous = self.load
        legs, d, turn = super().step(depth,rot,gyro,speed,cmd,delta,velocity)
        self.support_trend = .6*self.support_trend + .4*clip((self.load-previous)*4.,1.)
        w = self.tuning
        for j in range(4):
            axle = j//2
            lift = -legs[j,2]
            # Delay extension only while a wheel is still unloaded. The
            # previous command decays with the fitted time constant.
            tau = w[6+axle]*self.variation
            if self.feedback and tau and self.force[j]<20. and self.held[j]>max(0.,lift):
                extra = max(0., self.held[j]-lift)*tau/(.02+tau)
                lift = clip(lift+extra,.4)
                legs[j,2] = -lift
                legs[j,1] = clip(legs[j,1]+extra*self.w[6+axle],.25)
            self.held[j] = lift
        if self.variation:
            activity = self.variation*min(1.,3.*max(map(abs,self.held)))
            for axle, k in enumerate((2,5)):
                request = activity*(w[9]+(1-2*axle)*self.load*w[8])
                adjusted = clip(d[k]+request,5.)
                self.assist[axle] += float(adjusted-d[k])
                d[k] = adjusted
        return legs, d, turn
