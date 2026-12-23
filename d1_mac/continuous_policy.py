"""Camera-conditioned action residuals over a continuous command-speed domain."""
from pathlib import Path
import numpy as np

from .hard_policy import ramp

BASELINE = Path(__file__).parent/'results/hard/fit/final.npz'
VERSION = 'D1-continuous-v1'
CENTRES = np.linspace(.45,.80,5)
BASIC = 20+len(CENTRES)+4
SIZE = BASIC+(len(CENTRES)+1)*8


def validate(w):
    if w.shape!=(SIZE,) or not np.isfinite(w).all():
        raise ValueError('Invalid continuous action weights')
    return w


def save(path,w):
    with np.load(BASELINE,allow_pickle=False) as src:
        np.savez(path,**dict(src),continuous=validate(w),continuous_version=VERSION)


def velocity(path):
    """None denotes the frozen historical actor and retains its original perception limits."""
    with np.load(BASELINE,allow_pickle=False) as a,np.load(path,allow_pickle=False) as b:
        extra = set(b.files)-set(a.files)
        for k in a.files:
            if k not in b or a[k].dtype!=b[k].dtype or not np.array_equal(a[k],b[k]):
                raise ValueError('Different gait prior: '+k)
        if not extra:
            return None
        if extra!={'continuous','continuous_version'} or str(b['continuous_version'])!=VERSION:
            raise ValueError('Different continuous policy schema')
        return validate(b['continuous'])


def basis(cmd):
    # All five centres contribute, including between training speeds.
    weights = np.exp(-.5*((cmd-CENTRES)/.061)**2)
    return weights/weights.sum()


class Continuous:
    def __init__(self,w,version=VERSION):
        if version!=VERSION:
            raise ValueError('Unsupported continuous controller')
        self.set_weights(w)
        self.engaged = False
        self.pairs,self.drives = [],[]

    def set_weights(self,w):
        w = validate(w)
        self.actions = w[:20].reshape(2,10)
        self.gate = w[20:BASIC]
        self.climb = w[BASIC:].reshape(-1,8)

    def project(self,edges,speed):
        self.speed = speed
        # Preserve the measured rise for this head. The frozen gait prior
        # gets only in-distribution heights and never sees a fake step on flat.
        if all(h<=.055 for _,h in edges):
            return edges
        return [(d,min(.055,h) if h<=.085 else h) for d,h in edges]

    def exchange(self,cmd,obs,u):
        features = np.r_[basis(cmd),u-1.,obs[4],obs[5],np.clip((cmd-self.speed)*8.,-1.,1.)]
        scale = 1.+np.tanh(self.gate@features)
        return u*np.tanh(scale*(self.actions[0]+(cmd-.625)*5.*self.actions[1]))

    def plan(self,terrain,edges,d,obs,trigger,gain):
        i = next(j for j,e in enumerate(edges) if e[0]==d)
        pos = terrain.travel+d
        cmd = .625+obs[0]/5.
        rise = edges[i][1]
        correction = np.zeros(4)
        for y,front in self.pairs:
            if abs(pos-y)<.065:
                correction[::2] += front
        if 0<i<len(edges)-1:
            # Visibility and the change of riser height are local camera cues.
            # No velocity window, step number, course ID or contact sensor.
            gap = d-edges[i-1][0]
            u = ramp((.299-gap)/.008)*ramp((rise-.0505)/.002)*ramp((rise-edges[i+1][1]-.001)/.003)
            if u:
                self.engaged = True
                a = self.exchange(cmd,obs,u)
                correction += a[:4]
                self.pairs.append((terrain.travel+edges[i+1][0],a[4:6]))
                self.drives.append((pos+.035,.188,a[6:].reshape(2,2)))
        high = ramp((rise-.055)/.005)
        if high:
            self.engaged = True
            features = np.r_[basis(cmd),np.clip((rise-.065)/.015,-1.,1.)]
            a = high*np.tanh(features@self.climb)
            correction += a[:4]
            self.drives.append((pos-.16,.18,np.array([[a[4],a[5]],[0.,0.]])))
            self.drives.append((pos+.13,.18,np.array([[0.,0.],[a[6],a[7]]])))
        if not self.engaged or not np.any(correction):
            return trigger,gain
        correction = np.clip(correction,-1.,1.)
        return np.clip(trigger+.028*correction[:2],.08,.24),gain*(1.+.09*correction[2:])

    def drive(self,terrain,cmd,speed,action):
        for x,width,coeff in self.drives:
            phase = ramp(1.-abs(terrain.travel-x)/width)
            if phase:
                rate = coeff @ [1.,np.clip((cmd-speed)*4.,-1.,1.)]
                action[2::3] = np.clip(action[2::3]+1.5*phase*rate,-5.,5.)
        return action
