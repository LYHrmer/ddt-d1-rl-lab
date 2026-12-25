"""Command derivative and contact feedback while slowing down on stair ascents."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .grip_online import clip
from .grip_wide import Wide

ROOT = Path(__file__).parent / 'results/stair_wide'
LIMIT = np.array([.130, .185, 4., .140, .185, 4., .105, .105, 3., 3., 3., 3.])


@lru_cache(None)
def brake_weights():
    v = np.asarray(json.loads((ROOT/'brake.json').read_text())['selected']['weights'])
    if v.shape != LIMIT.shape or not (abs(v) <= LIMIT).all():
        raise ValueError('Invalid command transfer policy')
    v.flags.writeable = False
    return v


class Braking:
    """Additional bounded action during a decrease in requested forward speed."""
    def reset(self):
        super().reset()
        self.last_request = None
        self.braking = 0.

    def step(self, body, speed, edges, delta, axle, force):
        out = super().step(body, speed, edges, delta, axle, force)
        cmd = body[0]
        if cmd <= 0.:
            return out
        drop = 0. if self.last_request is None else self.last_request - cmd
        self.last_request = cmd
        # A gradual change in command can span multiple changes of support.
        self.braking = max(.973*self.braking, .8*self.braking + .2*clip(drop/.002))
        if self.braking < .01 or out is delta:
            return out
        phase = max((min(1., (.47-x)/.15, (x+.33)/.13) for x,h in edges if .073<h<=.125), default=0.)
        if phase <= 0.:
            return out
        front, rear = sum(force[:2]), sum(force[2:])
        imbalance = (front-rear)/(front+rear+60.)
        f, r = clip(-out[1]*2.5), clip(-out[4]*2.5)
        e = max(-1., min(1., (cmd-speed)*4))
        w = self.brake_action
        bias = np.array([w[0]*f, f*(w[1]+imbalance*w[6]),
                         w[2]*r + w[8]*e + w[10]*imbalance,
                         w[3]*r, r*(w[4]-imbalance*w[7]),
                         w[5]*f + w[9]*e - w[11]*imbalance])
        return np.clip(out + phase*self.braking*bias, [-.25,-.40,-5.]*2, [.25,.40,5.]*2)


class Transfer(Braking, Wide):
    """Deployed native stair policy. Constant commands use Wide unchanged."""
    @property
    def brake_action(self):
        return brake_weights()
