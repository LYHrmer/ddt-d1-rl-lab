"""Continuous command-change residual over Relay. Sensor and command inputs only."""
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np

from .quad_policy import clip
from .relay_policy import Relay

FILE = Path(os.environ.get('D1_STRIDE_POLICY', Path(__file__).parent/'results/stride/policy.json'))
VERSION = 'D1-stride-v1'
KEYS = ('front_preview', 'rear_preview', 'front_braking', 'rear_braking',
        'load_preview', 'transfer', 'push', 'speed_gap', 'front_hip', 'rear_hip')
LOW = np.array([-.04, -.035, -.045, -.035, -.052, -1.6, -1.3, -2., -.12, -.12])
HIGH = np.array([.052, .04, .06, .04, .052, 1.6, 1.3, 2., .12, .12])
STD = np.array([.013, .009, .015, .012, .018, .46, .43, .72, .04, .04])
INIT = np.array([.005, 0., .012, -.005, .01, .3, .18, .3, -.025, 0.])


def check(weights):
    w = np.asarray(weights, float)
    if w.shape != INIT.shape or not (np.isfinite(w) & (w >= LOW) & (w <= HIGH)).all():
        raise ValueError('Invalid Stride weights')
    return w


def save(path, weights):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(version=VERSION, parameters=dict(zip(KEYS, check(weights).tolist(), strict=True)))
    path.write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')


@lru_cache(maxsize=4)
def load(path=FILE):
    data = json.loads(path.read_text())
    if data.get('version') != VERSION or set(data.get('parameters', {})) != set(KEYS):
        raise ValueError('Wrong Stride policy')
    return check([data['parameters'][k] for k in KEYS])


class Stride(Relay):
    def __init__(self, weights=None, *, feedback=True):
        self.params = tuple(map(float, load() if weights is None else check(weights)))
        super().__init__(feedback=feedback)

    def reset(self):
        super().reset()
        self.prev_cmd = None
        self.change = self.braking = 0.

    def surface(self, rear, side, x, lead):
        if self.change:
            w = self.params
            # Opposite lead shifts allow one axle to keep supporting the body.
            shift = w[rear] + (1-2*rear)*self.load*w[4]
            lead += self.change*shift + self.braking*w[2+rear]
        return super().surface(rear, side, x, lead)

    def step(self, depth, rot, gyro, speed, cmd, delta, velocity):
        # Exponentially weighted command variation. Initial engagement is not
        # a gear change. Same constant command gives the frozen policy exactly.
        diff = 0. if self.prev_cmd is None else (self.prev_cmd-cmd)/.2
        self.prev_cmd = cmd
        self.change = min(1., .98*self.change + abs(diff))
        self.braking = clip(.98*self.braking + diff, 1.)
        legs, d, turn = super().step(depth, rot, gyro, speed, cmd, delta, velocity)
        if self.change:
            w = self.params
            active = self.change*min(1., 3.*max(map(abs, self.flex)))
            push = w[6] + w[7]*clip(cmd-speed, .5)
            for axle in (0, 1):
                for j in (2*axle, 2*axle+1):
                    legs[j, 1] = clip(legs[j, 1] + self.change*w[8+axle]*self.flex[j], .25)
                k = 3*axle+2
                new = clip(d[k] + active*(push+(1-2*axle)*w[5]*self.load), 5.)
                self.assist[axle] += float(new - d[k])
                d[k] = new
        return legs, d, turn
