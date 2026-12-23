"""Camera-relative wheel corrections and phase-dependent posture residuals."""
from pathlib import Path

import numpy as np

from .split_policy import SCHEMA as SPLIT, SplitLift, load_split

SCHEMA = 'D1-smooth-v1'
BASELINE = Path(__file__).parent/'results/split/guard/split.npz'
CENTERS = np.array([.33, .245, .16, .075, -.015, -.09, -.155])
SENSORS = ('pitch','pitch_rate','velocity_error')
LEG = (*SENSORS, 'return', 'prepare','swing','recent_flex','other_flex','other_recent','command')
DRIVE = (*SENSORS, *('distance_%g'%c for c in CENTERS))
SHAPE = (2,6,len(LEG))
LIMIT = np.array([.085,.135,2.4,.10,.19,2.4])


def mix(cmd):
    """Continuous interpolation in command speed, shared by every riser."""
    return max(0.,min(1.,(cmd-.55)/.20))


def initial():
    """Seed an earlier rear load and softer release from development probes."""
    w = np.zeros(SHAPE)
    w[1,3,3:6] = np.array([-.002,0.,-.008])/LIMIT[3]
    w[1,4,3:6] = np.array([-.016,.083,-.018])/LIMIT[4]
    return w


class SmoothLift:
    max_rise = .055

    def __init__(self, base, weight):
        self.base = base
        self.weight = weight
        # Retain the prior's private history and reference-only leg gates.
        self.base.control = self.control
        self.reset()

    def reset(self):
        self.base.reset()
        self.inertial = 0.

    @property
    def weight(self):
        return self._weight

    @weight.setter
    def weight(self, value):
        if value.shape != SHAPE or not np.isfinite(value).all():
            raise ValueError('Invalid smooth residual')
        self._weight = value

    def control(self,ref,gate,x):
        out = SplitLift.control(self.base,ref,gate,x)
        for axle in (0,1):
            i = 3*axle
            if not gate[i]:
                continue
            now, old = x[6+axle],x[10+axle]
            phase = [min(1.,max(0.,(now-old)*1.65)),min(1.,max(0.,2.*now)),min(1.,max(0.,-now))]
            features = [x[4],x[5],x[2],*phase,old,x[7-axle],x[11-axle],x[1]]
            cmd = self.head[i:i+2] @ features
            out[i:i+2] += gate[i]*LIMIT[i:i+2]*np.clip(cmd,-1.,1.)
        return out

    def coefficients(self,cmd):
        t = mix(cmd)
        return (1.-t)*self.weight[0]+t*self.weight[1]

    def step(self,body,wheel,edges):
        cmd = float(body[0])
        self.head = self.coefficients(cmd)
        self.base.inertial = self.inertial
        out = self.base.step(body,wheel,edges)
        if cmd <= 0.:
            self.inertial = 0.
            return out
        local = [d for d,h in edges if -.245 < d < .42 and .034 <= h <= self.max_rise]
        if not local:
            return out
        # Wheel features do not read a leg command or phase.
        phases = np.maximum(0.,1.-np.abs(CENTERS-np.array(local)[:,None]).min(axis=0)/.09)
        envelope = min(1.,max(phases)*2.)
        x = np.empty(len(DRIVE))
        x[:3] = np.clip([body[3]*.5,body[4]*1.7,(cmd-self.inertial)*4.],-1.5,1.5)
        x[3:] = phases
        out[2::3] += envelope*LIMIT[2::3]*np.tanh(self.head[2::3] @ x)
        out[2::3] = np.clip(out[2::3],-5.,5.)
        return out


def save(path,weight):
    if weight.shape!=SHAPE or not np.isfinite(weight).all():
        raise ValueError('Invalid smooth checkpoint')
    with np.load(BASELINE,allow_pickle=False) as f:
        np.savez(path,**(dict(f)|dict(schema=SCHEMA,smooth=weight)))


def load_smooth(data,actor):
    if data['schema'].item()!=SCHEMA:
        raise ValueError('Unexpected smooth schema')
    base = load_split(dict(data)|dict(schema=np.array(SPLIT)), actor)
    return SmoothLift(base,data['smooth'])
