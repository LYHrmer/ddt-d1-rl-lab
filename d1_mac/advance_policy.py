"""Two trainable speed anchors with a frozen high-speed endpoint."""
from pathlib import Path

import numpy as np

from . import smooth_policy as smooth

BASELINE = Path(__file__).parent / 'results/smooth/smooth.npz'
SCHEMA = 'D1-advance-v1'
SHAPE = smooth.SHAPE
KNOTS = (.55, .60, .75)


def blend(cmd):
    """Piecewise-linear weights shared across all approaches and stair indices."""
    low, mid, high = KNOTS
    if cmd <= mid:
        u = max(0., (cmd-low)/(mid-low))
        return 1.-u, u, 0.
    u = min(1., (cmd-mid)/(high-mid))
    return 0., 1.-u, u


def initial():
    # Warm-start with a shorter front correction and an earlier rear push.
    with np.load(BASELINE, allow_pickle=False) as f:
        lo, hi = f['smooth']
    w = np.stack([lo, .75*lo+.25*hi])
    w[0,4,4] += .041 / smooth.LIMIT[4]
    w[0,4,0] -= .013 / smooth.LIMIT[4]
    w[0,4,5] -= .010 / smooth.LIMIT[4]
    w[1,1] -= .45*lo[1]
    w[1,4,4] += .041 / smooth.LIMIT[4]
    return w


class AdvanceLift(smooth.SmoothLift):
    def __init__(self, previous, weight):
        self.frozen = previous.weight.copy()
        super().__init__(previous.base, weight)

    def coefficients(self, cmd):
        a,b,c = blend(cmd)
        if c == 1.:
            # Reproduce the exact float operation at 0.75 m/s (mix rounds below one).
            t = smooth.mix(cmd)
            return (1.-t)*self.frozen[0]+t*self.frozen[1]
        return a*self.weight[0]+b*self.weight[1]+c*self.frozen[1]


def save(path, w):
    if w.shape != SHAPE or not np.isfinite(w).all():
        raise ValueError('Invalid advance checkpoint')
    with np.load(BASELINE, allow_pickle=False) as f:
        np.savez(path, **(dict(f) | dict(schema=SCHEMA, advance=w)))


def load_advance(data, actor):
    if data['schema'].item() != SCHEMA:
        raise ValueError('Unexpected advance schema')
    previous = smooth.load_smooth(dict(data) | dict(schema=np.array(smooth.SCHEMA)), actor)
    return AdvanceLift(previous, data['advance'])
