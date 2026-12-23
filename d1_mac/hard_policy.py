"""Learn a local two-axle correction for uneven flights at low speeds."""
from pathlib import Path
import numpy as np

BASELINE = Path(__file__).parent/'results/efficient/fit/final.npz'
PILOT = 'D1-handover-v1'
VERSION = 'D1-handover-low-v2'
SIZE = 10


def validate(w):
    if w.shape!=(SIZE,) or not np.isfinite(w).all():
        raise ValueError('Expected ten finite handover parameters')
    return w


def save(path,w):
    with np.load(BASELINE,allow_pickle=False) as src:
        np.savez(path,**dict(src),handover=validate(w),handover_version=VERSION)


def velocity(path):
    """Require identical frozen controls and a versioned residual, or the incumbent."""
    with np.load(BASELINE,allow_pickle=False) as a,np.load(path,allow_pickle=False) as b:
        extra = set(b.files)-set(a.files)
        for k in a.files:
            if k not in b or a[k].dtype!=b[k].dtype or not np.array_equal(a[k],b[k]):
                raise ValueError('Different base control: '+k)
        if not extra:
            return np.zeros(SIZE)
        if extra!={'handover','handover_version'} or str(b['handover_version'])!=VERSION:
            raise ValueError('Different handover policy schema')
        return validate(b['handover'])


def ramp(x):
    return min(1.,max(0.,x))


def exposure(speed,gap,rise,following_rise,version=VERSION):
    # Camera geometry only. A short approach to a taller riser and then a
    # lower rise can leave the other axle airborne during the pull-up.
    # Strong corrections were trained over 0.514–0.540 m/s. Smoothly
    # withdraw them outside this support instead of extrapolating into
    # a different gait. Keep the first pilot readable for comparisons.
    if version not in (VERSION,PILOT):
        raise ValueError('Unknown handover version')
    speed_weight = (ramp((.68-speed)/.12) if version==PILOT else
                    ramp((.55-speed)/.01)*ramp((speed-.50)/.01))
    return (speed_weight*ramp((.299-gap)/.008)*
            ramp((rise-.0505)/.002)*ramp((rise-following_rise-.001)/.003))


class Handover:
    """Plan once per confirmed edge. Odometer coordinates survive the near blind zone."""
    def __init__(self,w,version=VERSION):
        if version not in (VERSION,PILOT):
            raise ValueError('Unsupported handover version')
        self.version = version
        self.set_weights(w)
        self.pairs = []
        self.engaged = False

    def set_weights(self,w):
        self.actions = np.tanh(validate(w))

    def plan(self,terrain,edges,d,obs,trigger,gain):
        i = next(j for j,e in enumerate(edges) if e[0]==d)
        position = terrain.travel+d
        prior = max((u for x,y,u in self.pairs if abs(position-y)<.065),default=0.)
        u = 0.
        if 0<i<len(edges)-1:
            u = exposure(.625+obs[0]/5.,d-edges[i-1][0],edges[i][1],edges[i+1][1],self.version)
            if u:
                self.engaged = True
                self.pairs.append((position,terrain.travel+edges[i+1][0],u))
        if not (u or prior):
            return trigger,gain
        w = self.actions
        # First edge, both axles, plus the approaching front leg on the successor.
        correction = u*w[:4]
        correction[0] += prior*w[4]
        correction[2] += prior*w[5]
        correction = np.clip(correction,-1.,1.)
        return np.clip(trigger+.028*correction[:2],.08,.24),gain*(1.+.09*correction[2:])

    def drive(self,terrain,cmd,speed,action):
        if not self.pairs or cmd<=0.:
            return action
        # Continuous over the approach and landing. Measure distance in the
        # local odometry frame and the speed error from inertial feedback.
        strength = max(u*ramp(1.-abs(terrain.travel-x-.035)/.188) for x,_,u in self.pairs)
        if strength:
            x = np.array([1.,np.clip((cmd-speed)*4.,-1.,1.)])
            delta = self.actions[6:].reshape(2,2) @ x
            action[2::3] = np.clip(action[2::3]+1.5*strength*delta,-5.,5.)
        return action
