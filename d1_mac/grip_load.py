"""Short-horizon axle load predictor and recovery residual on slippery stairs."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .grip_online import Online, clip

ROOT = Path(__file__).parent / 'results/grip_load'
FIELDS = ('front_hip', 'front_knee', 'front_wheel', 'rear_hip', 'rear_knee', 'rear_wheel')
LIMIT = np.array([.12, .24, 3.] * 2)
VERSION = 'load-20-40-v1'


def features(body, speed, axle, force, delta, dv):
    """No absolute position, terrain labels or simulator dynamics parameters."""
    f, b = sum(force[:2])/500., sum(force[2:])/500.
    p, r = float(body[3]), float(body[4])
    u, v = delta[1], delta[4]
    return (1., float(body[0])-speed, p*.4, r*2., axle[0]-speed, axle[1]-speed, f, b,
            delta[0], u, delta[3], v, dv*5., f*f, b*b, f*b, abs(r),
            abs(u), abs(v), f*u, b*v, p*v, r*u)


def intervention(cmd, speed, dv, predicted):
    # A sharp deceleration with forecast front-heavy support leaves little
    # rear traction to sustain the climb. Intervene before rolling backwards.
    front, rear = predicted
    return (clip((.85-speed/cmd)*5.) * clip((-dv-.07)*10.) *
            clip((front-rear-75.)/150.))


@lru_cache(None)
def load():
    data = json.loads((ROOT/'policy.json').read_text())
    action = np.array(data['control'], float)
    predictor = np.array(data['predictor'], float)
    if (data['version'] != VERSION or data['fields'] != list(FIELDS)
            or action.shape != LIMIT.shape or not (abs(action) <= LIMIT).all()
            or predictor.shape != (23, 2) or not np.isfinite(predictor).all()):
        raise ValueError('Invalid load transfer policy')
    predictor.flags.writeable = False
    action.flags.writeable = False
    return action, predictor


class Predictive(Online):
    def __init__(self, weights=None):
        super().__init__()
        self.action, self.predictor = load() if weights is None else weights

    def reset(self):
        super().reset()
        self.prev_speed = None
        self.support = (0., 0.)
        self.boost = 0.
        self.corrections = 0

    def step(self, body, speed, edges, delta, axle, force):
        dv = 0. if self.prev_speed is None else speed-self.prev_speed
        self.prev_speed = speed
        out = super().step(body, speed, edges, delta, axle, force)
        if out is delta:
            self.boost = 0.
            self.support = (0., 0.)
            return out
        x = features(body, speed, axle, force, delta, dv)
        self.support = np.maximum(0., np.asarray(x) @ self.predictor)
        gain = intervention(float(body[0]), speed, dv, self.support)
        self.boost = max(gain, .80*self.boost)
        if self.boost < .03:
            return out
        self.corrections += 1
        return np.clip(out+self.boost*self.action, [-.25, -.40, -5.]*2, [.25, .40, 5.]*2)
