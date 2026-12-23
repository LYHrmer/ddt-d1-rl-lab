"""Causal D435 surface statistics for continuous wheel and swing adaptation."""
from pathlib import Path
from functools import lru_cache
import numpy as np

from .confidence_policy import ConfidenceMap
from .continuous_policy import Continuous
from .elevation import DX, X, MAX_AGE

BASELINE = Path(__file__).parent/'results/continuous/fit/final.npz'
VERSION = 'D1-grid-curriculum-v1'
# Four timing/gain and two drive outputs. Entries include near and far
# changes of height and cross-track support, not the index of a riser.
N_PLAN = 10
N_DRIVE = 6
P = N_PLAN*6
SIZE = P+2*N_DRIVE
LANES = np.array([[4,5,6,7],[8,9,10,11],[12,13,14,15]])
FEATURES = ('level','speed','preceding','following','rise','speed_x_rise',
            'uneven','gap','pitch','speed_error')


def validate(w):
    if w.shape!=(SIZE,) or not np.isfinite(w).all():
        raise ValueError('Invalid curriculum policy')
    return w


@lru_cache(maxsize=1)
def prior():
    with np.load(BASELINE,allow_pickle=False) as data:
        return data['continuous']


def save(path,w):
    with np.load(BASELINE,allow_pickle=False) as data:
        np.savez(path,**dict(data),curriculum=validate(w),curriculum_version=VERSION)


class CorridorMap(ConfidenceMap):
    """Summarize wheel corridors and central support after every fused exposure.

    Heights stay in the rolling map's local vertical datum. A low count,
    stale surface or missing neighbour cannot generate a height difference.
    """
    def clear(self):
        super().clear()
        self.field = None
        self.road = np.zeros(3)
        self.scan_tick = -1

    def _fuse(self,at,travel,cloud):
        super()._fuse(at,travel,cloud)
        self.summarize_grid()

    def summarize_grid(self):
        z = self.z[:,LANES]
        age = self.last_tick-self.stamp[:,LANES]
        w = np.minimum(1.,self.count[:,LANES]*.5)*np.maximum(0.,1.-age/(MAX_AGE+1))
        w = np.where(np.isfinite(z),w,0.)
        total = w.sum(2)
        h = (np.where(w>0.,z,0.)*w).sum(2)/np.maximum(total,1.e-8)
        self.field = (self.station*DX, h, np.minimum(total*.5,1.))
        self.scan_tick = self.last_tick
        # Observe slopes under the two axles and ahead. Reject discontinuities
        # in the grade estimate. Cross-track dispersion remains a separate cue.
        band = (X>-.24)&(X<.56)
        heights = h[band]
        valid = total[band]>.45
        dh = np.diff(heights,axis=0)
        good = valid[1:]&valid[:-1]&(np.abs(dh)<.022)
        self.road.fill(0.)
        if good.sum()>=15:
            diffs = dh[good]
            grade = float(np.median(diffs))/DX
            rough = float(np.mean(np.abs(diffs-grade*DX)))
            mask = valid[:,0]&valid[:,2]
            skew = float(np.mean(np.abs(heights[mask,0]-heights[mask,2]))) if mask.any() else 0.
            self.road[:] = (grade,rough,skew)

    def support(self,d):
        """Current and adjacent tread changes, confidence, lateral skew in metres."""
        if self.field is None or self.last_tick-self.scan_tick>25:
            return np.zeros(5)
        origin,h,confidence = self.field
        # Average four longitudinal cells in each strip. Avoid wall returns.
        offsets = np.array([-.39,-.09,.09,.39])
        k = np.floor((self.travel+d+offsets-origin+.6)/DX).astype(int)
        idx = k[:,None]+np.arange(-2,2)
        inside = (idx>=0)&(idx<len(X))
        take = np.clip(idx,0,len(X)-1)
        w = confidence[take]*inside[:,:,None]
        mass = w.sum(1)
        mean = (h[take]*w).sum(1)/np.maximum(1.e-8,mass)
        paired = (mass[:-1]>=.75)&(mass[1:]>=.75)
        delta = np.diff(mean,axis=0)
        values = [float(np.median(row[mask])) if mask.sum()>=2 else 0.
                  for row,mask in zip(delta,paired)]
        q = min(1.,float(np.minimum(mass[1],mass[2]).sum())/5.)
        skew = np.ptp(delta[1,paired[1]]) if paired[1].sum()>=2 else 0.
        return np.array([*values,q,skew])


class GridControl(Continuous):
    def __init__(self,w,version=VERSION,*,embedded=None):
        if version!=VERSION:
            raise ValueError('Unsupported grid policy')
        Continuous.set_weights(self,prior() if embedded is None else embedded)
        self.pairs,self.drives = [],[]
        self.engaged = False
        self.set_weights(w)
        self.plans = []
        self.road_ticks = 0
        self.near = False

    def set_weights(self,w):
        self.planner = validate(w)[:P].reshape(6,N_PLAN)
        self.wheels = w[P:].reshape(2,N_DRIVE)
        self.road_enabled = bool(np.any(self.wheels))

    def project(self,edges,speed):
        self.speed = speed
        self.near = any(-.38<d<.72 for d,_ in edges)
        # The legacy actor still sees its calibrated input range. Keep the
        # unmodified face heights for the grid policy's plan below.
        return [(d,min(h,.055) if h<=.125 else h) for d,h in edges]

    def plan(self,terrain,edges,d,obs,trigger,gain):
        t,g = super().plan(terrain,edges,d,obs,trigger,gain)
        previous,rise,following,q,skew = terrain.support(d)
        # A fresh, paired support measurement is required for an adaptation.
        # This deadband also prevents millimetre noise changing a nominal gait.
        u = q*np.clip((rise-.055)/.010,0.,1.)
        if u<=0.:
            return t,g
        self.engaged = True
        h = np.clip((rise-.070)/.012,-1.5,2.)
        x = np.array([1.,obs[0],np.clip(previous/.065,-1.,1.),np.clip(following/.065,-1.,1.),
                      h,obs[0]*h,min(1.,skew/.01),np.clip((obs[2]-1.)*10.,-1.,1.) if obs[2]>0. else 0.,
                      obs[5],np.clip((.625+obs[0]/5.-self.speed)*6.,-1.,1.)])
        a = u*np.tanh(self.planner@x)
        if hasattr(self,'adapt'):
            a = self.adapt(terrain,d,x,u,rise,a)
        new_t = np.clip(t+np.array([.023,.043])*a[:2],.08,.255)
        new_g = g*(1.+.24*a[2:4])
        pos = terrain.travel+d
        self.plans.append((pos,rise,q,*a))
        self.drives.append((pos-.17,.15,np.array([[a[4],0.],[0.,0.]])))
        self.drives.append((pos+.14,.15,np.array([[0.,0.],[a[5],0.]])))
        return new_t,new_g

    def drive(self,terrain,cmd,speed,action):
        action = super().drive(terrain,cmd,speed,action)
        if not self.road_enabled or self.near or terrain.scan_tick<0 or terrain.last_tick-terrain.scan_tick>15:
            return action
        grade,rough,skew = terrain.road
        u = min(1.,max(0.,(abs(grade)-.055)/.18,(rough-.003)/.005,(skew-.009)/.035))
        if u:
            self.engaged = True
            self.road_ticks += 1
            x = np.clip([grade/.4,abs(grade)/.4,rough/.01,skew/.04,
                         (cmd-speed)*5.,(cmd-.625)*5.],-1.5,1.5)
            action[2::3] = np.clip(action[2::3]+u*2.*np.tanh(self.wheels@x),-5.,5.)
        return action
