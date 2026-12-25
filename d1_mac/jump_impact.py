"""IMU-conditioned compliance residual after clearance, evaluated at 50 Hz."""
from functools import lru_cache
import json
from pathlib import Path

from .jump_recovery import recovery_weights

ROOT = Path(__file__).parent/'results/jump_impact'
# Columns per phase: front thigh/knee, back thigh/knee, and wheel speed.
# Last three parameters are feedback gains on pitch rate in successive phases.
SCALE = (.022,.045,.032,.044, .065,
         .022,.042,.023,.05, .07,
         .026,.048,.022,.048, .065,
         .017,.042,.017,.037, .054,
         .012,.018,.012,.016, .035,
         .020,.022,.016)


@lru_cache(maxsize=1)
def impact_weights():
    pair = []
    for name in ('level','pitched'):
        x = json.loads((ROOT/(name+'.json')).read_text())['residual']
        if len(x)!=len(SCALE) or not all(abs(v)<=3*s+1e-10 for v,s in zip(x,SCALE)):
            raise ValueError('Invalid landing compliance parameters')
        pair.append(x)
    return dict(recovery_weights(),impact=pair)


def blend(pair,pitch,rate):
    """Freeze predicted touchdown attitude before changing the first leg target."""
    t = min(1.,max(0.,(pitch+.045*rate-.049)/.029))
    return tuple(a+t*(b-a) for a,b in zip(*pair))


def soften(i,rate,wheel,legs,x):
    if i<31 or i>=49 or x is None:
        return wheel,legs
    # Yield at contact, then taper to the existing driving handover.
    phase = 0 if i<34 else 1 if i<36 else 2 if i<38 else 3 if i<41 else 4
    fade = min(1.,(49-i)/5.)
    k = phase*5
    damping = max(-.06,min(.06,rate*x[25+(0 if i<35 else 1 if i<39 else 2)]))
    out = []
    for j,(hip,t,q) in enumerate(legs):
        a = k if j<2 else k+2
        offset = damping if j<2 else -damping
        out.append((hip,max(-.25,min(.25,t+fade*x[a])),
                    max(-.4,min(.4,q+fade*(x[a+1]+offset)))))
    return max(-1.,min(1.,wheel+fade*x[k+4])),tuple(out)
