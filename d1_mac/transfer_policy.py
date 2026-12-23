"""Couple successive measured edges without giving the actor the course layout."""
from pathlib import Path
import numpy as np

from .advance_policy import blend
from .smooth_policy import LIMIT

BASELINE = Path(__file__).parent/'results/robust/fit/final.npz'
VERSION = 'D1-transfer-v1'
# Timing and gain per axle at two speed anchors, differential wheel feedback,
# and high-speed adjustments to the rear leg basis (radians).
SIZE = 2*4*5+2*4+4


def geometry_features(obs):
    """Signed gaps and rise from the camera planner's normalized observation."""
    # The ATEC planner substitutes 60 cm for absent neighbours.
    gaps = .30*(1.-obs[2:4])
    gaps = np.where(np.abs(gaps)<.06,gaps,0.)
    # Deadbands suppress changes on flat, nominally spaced stairs due to Z16 rounding.
    gaps = np.sign(gaps)*np.maximum(0.,np.abs(gaps)-.0015)/.0135
    height = (obs[1]-1.)*.005
    height = np.sign(height)*max(0.,abs(height)-.0008)/.0032
    level = min(1.,max(abs(gaps[0]),abs(gaps[1]),abs(height)))
    return np.clip([*gaps,height,level*obs[4],level*obs[5]],-1.5,1.5)


def save(path,w):
    if w.shape!=(SIZE,) or not np.isfinite(w).all():
        raise ValueError('Invalid transfer parameters')
    with np.load(BASELINE,allow_pickle=False) as f:
        np.savez(path,**dict(f),transfer=w,transfer_version=VERSION)


class TransferLift:
    """Schedule the two axles once per edge. Correct wheel speed at 50 Hz."""
    def __init__(self,prior,data):
        if str(data['transfer_version'])!=VERSION:
            raise ValueError('Unexpected transfer policy')
        self.prior = prior
        self.inertial = 0.
        self.terrain = prior.terrain
        self.frozen = prior.prior.frozen.copy()
        self.set_weight(data['transfer'])
        prior.prior.base.prior.adapt = self.plan

    def set_weight(self,w):
        if w.shape!=(SIZE,) or not np.isfinite(w).all():
            raise ValueError('Invalid transfer policy')
        self.plans = w[:40].reshape(2,4,5)
        self.drive = w[40:48].reshape(2,4)
        a = self.prior.prior
        a.frozen = self.frozen.copy()
        for (j,k),change in zip(((4,4),(4,5),(3,5),(4,3)),w[48:]):
            a.frozen[1,j,k] += change/LIMIT[j]

    def plan(self,obs,trigger,gain):
        v = .625+obs[0]/5.
        a,_,_ = blend(v)
        features = geometry_features(obs)
        change = (a*self.plans[0]+(1.-a)*self.plans[1]) @ features
        # 15 mm of extra timing travel and 7% of reference gain at most.
        return (np.clip(trigger+.015*np.tanh(change[:2]),.08,.24),
                gain*(1.+.07*np.tanh(change[2:])))

    def step(self,body,wheel,edges):
        self.prior.inertial = self.inertial
        result = self.prior.step(body,wheel,edges)
        v = float(body[0])
        if v<=0. or len(edges)<2:
            return result
        # Nearby treads enter and leave the support exchange region continuously.
        # No contacts, reference coordinates or terrain ID are measured here.
        u = g = 0.
        for (rear,_),(front,_) in zip(edges,edges[1:]):
            gap = front-rear-.30
            if abs(gap)>.06:
                continue
            e = min(1.,max(0.,(abs(gap)-.0015)/.0135))
            phase = max(0.,1.-abs(rear+.09)/.16)
            if phase*e>u:
                u = phase*e
                g = np.sign(gap)
        if u:
            x = np.clip([g,(v-self.inertial)*4.,body[3]*.65,body[4]*1.7],-1.,1.)
            result[2::3] = np.clip(result[2::3]+u*.9*np.tanh(self.drive @ x),-5.,5.)
        return result
