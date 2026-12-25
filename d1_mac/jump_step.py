"""P1-style front/rear stepping primitive for a straight 5 x 4 cm strip.

Distance knots fitted by cross-entropy search in CPU MuJoCo. No access to
contact state or geometry IDs. Keep the parameters in sync with jump_step.js.
"""
import math

import numpy as np


# Each axle has an effective trigger offset, then 4 cm knots of thigh and
# calf angles (radians) and differential wheel rate (rad/s). The endpoints
# interpolate from/to zero. The vector policy keeps control of base speed.
_AXLES = (
    (0.177841, (
        (0.063394, -0.027843, -0.099715),
        (-0.013177, 0.386592, 1.92454),
        (0.235099, -0.314799, 3.554616),
        (0.1042, -0.391148, 1.970346),
        (-0.242812, -0.361698, 1.917748),
        (-0.230304, -0.109325, 3.412676),
        (-0.023104, -0.04847, 1.271337),
    )),
    (-0.188293, (
        (0.20395, 0.127188, -0.996784),
        (-0.165906, 0.17692, -0.539859),
        (0.134412, -0.371904, 2.488244),
        (0.129173, -0.370638, 2.560168),
        (-0.096825, -0.345339, 4.977855),
        (-0.106242, -0.252416, 0.545799),
        (-0.058946, -0.240894, -0.037182),
    )),
)
_ZERO = (0.,0.,0.)


def step_delta(dx,speed):
    """50 Hz axle offsets. dx is strip centre minus body centre in metres."""
    out = np.zeros(6)
    if speed<=0 or not math.isfinite(speed) or not math.isfinite(dx):
        return out
    for axle,(offset,knots) in enumerate(_AXLES):
        phase = (offset-dx)/.04+5
        k = math.floor(phase)
        if k < -1 or k >= len(knots):
            continue
        left = knots[k] if k>=0 else _ZERO
        right = knots[k+1] if k+1<len(knots) else _ZERO
        u = phase-k
        for i in range(3):
            out[3*axle+i] = (1-u)*left[i]+u*right[i]
    return out
