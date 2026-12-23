"""Learned residual actions directly from masked terrain patches and body signals."""
from pathlib import Path
import numpy as np
from .elevation import ElevationMap, DX
from .pace_policy import DIRECT_BOUNDS

BASELINE = Path(__file__).parent/'results/drive/drive.npz'
VERSION = 'D1-height-field-v1'
# 15 longitudinal patches on the left and right tyre paths. Each patch spans
# 7.5 cm longitudinally and 15 cm laterally around y = +/- 22.5 cm.
PATCH = (15,3,2,3)
COLUMNS = [4,5,6,13,14,15]
HIDDEN,INPUT = 10,14*2+4
SIZE = HIDDEN*(INPUT+6)
LIMIT = np.array([.018,.027,.62,.020,.032,.62])
CLIP = np.minimum(DIRECT_BOUNDS,[.25,.4,5.,.25,.4,5.])


def initial():
    rng = np.random.default_rng(261501)
    return np.r_[rng.normal(0.,.32,HIDDEN*INPUT),np.zeros(HIDDEN*6)]


def save(path,w):
    if w.shape!=(SIZE,) or not np.all(np.isfinite(w)):
        raise ValueError('Invalid elevation parameters')
    with np.load(BASELINE,allow_pickle=False) as f:
        np.savez(path,**dict(f),elevation=w,elevation_version=VERSION)


def features(m,body,speed):
    # Average only valid, fresh measurements. A hole must not create a cliff.
    # Window from -45 cm to +67.5 cm. All positions are relative to the body.
    z = m.z[6:51,:][:,COLUMNS].reshape(PATCH)
    n = m.count[6:51,:][:,COLUMNS].reshape(PATCH)
    age = m.last_tick-m.stamp[6:51,:][:,COLUMNS].reshape(PATCH)
    weight = np.minimum(n*.5,1.)*np.maximum(0.,1.-age/301.)
    mass = weight.sum((1,3))
    mean = (np.where(n>0,z,0.)*weight).sum((1,3))/np.maximum(1.e-8,mass)
    confidence = np.minimum(1.,mass/2.)
    diff = np.diff(mean,axis=0)
    # Smoothly interpolate to the fractional odometry offset of the rolling grid.
    diff = np.sign(diff)*np.maximum(0.,np.abs(diff)-.0015)
    diff *= np.minimum(confidence[1:],confidence[:-1])
    frac = (m.travel-m.station*DX)/(3.*DX)
    if frac>0:
        diff[:-1] += frac*np.diff(diff,axis=0)
    elif frac<0:
        diff[1:] += frac*np.diff(diff,axis=0)
    encoded = np.empty(INPUT)
    encoded[:-4] = np.clip(diff.ravel()/.05,-2.,2.)
    encoded[-4:] = np.clip([(float(body[0])-.6)*6.,(float(body[0])-speed)*4.,
                            body[3]*.6,body[4]*1.7],-1.5,1.5)
    return encoded


class ElevationLift:
    def __init__(self,prior,terrain,data):
        if str(data['elevation_version'])!=VERSION:
            raise ValueError('Unsupported terrain policy version')
        self.prior,self.terrain = prior,terrain
        self.inertial = 0.
        w = data['elevation']
        if w.shape!=(SIZE,) or not np.all(np.isfinite(w)):
            raise ValueError('Invalid terrain weights')
        self.encoder = w[:HIDDEN*INPUT].reshape(HIDDEN,INPUT)
        self.head = w[HIDDEN*INPUT:].reshape(6,HIDDEN)
        self.correction = np.zeros(6)

    def step(self,body,wheel,edges):
        self.prior.inertial = self.inertial
        base = self.prior.step(body,wheel,edges)
        self.correction.fill(0.)
        if body[0]<=0. or not self.terrain.count[6:51].any():
            return base
        x = features(self.terrain,body,self.inertial)
        # No detector bit or step count in the new branch. Magnitude vanishes
        # on level or unseen terrain. The old prior still schedules its own gait.
        scale = min(1.,np.max(np.abs(x[:-4]))*1.6)
        if scale==0. or not np.any(self.head):
            return base
        correction = scale*LIMIT*np.tanh(self.head @ np.tanh(self.encoder @ x))
        out = np.clip(base+correction,-CLIP,CLIP)
        self.correction[:] = out-base
        return out
