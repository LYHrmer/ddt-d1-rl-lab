"""Continuous stair transfer correction driven by observed geometry and body state."""
from pathlib import Path

import numpy as np

from .terrain_policy import Traction

BASELINE = Path(__file__).parent/'results/terrain/final.npz'
VERSION = 'D1-axle-transfer-v1'
PARAMS = ('front_in','front_repeat','rear_in','rear_repeat','front_gain','rear_gain',
          'push','differential','pitch_front_thigh','pitch_front_calf','swing_front','swing_rear',
          'lag','short_tread','pitch_rear_thigh','pitch_rear_calf')
BOUND = np.array([.030,.030,.035,.04,.26,.25,3.,2.5,.14,.14,.10,.11,4.,.025,.25,.16])
KNOTS = np.array([.50,.625,.765])
SHAPE = (len(KNOTS),len(PARAMS))


def validate(w):
    if w.shape!=SHAPE or not np.isfinite(w).all() or (np.abs(w)>BOUND+1.e-10).any():
        raise ValueError('Invalid axle transfer control')
    return w


def save(path,w):
    with np.load(BASELINE,allow_pickle=False) as data:
        np.savez(path,**dict(data),eight=validate(w),eight_version=VERSION)


def interpolate(w,cmd):
    i = int(cmd>KNOTS[1])
    u = max(0.,min(1.,(cmd-KNOTS[i])/(KNOTS[i+1]-KNOTS[i])))
    return (1.-u)*w[i]+u*w[i+1]


class AxleTransfer(Traction):
    def __init__(self,data):
        super().__init__(data)
        if str(data['eight_version'])!=VERSION:
            raise ValueError('Unsupported axle transfer policy')
        self.eight = validate(data['eight'])
        self.cues = []

    def plan(self,terrain,edges,d,obs,trigger,gain):
        t,g = super().plan(terrain,edges,d,obs,trigger,gain)
        face = next(h for x,h in edges if x==d)
        if not .072<face<=.125:
            return t,g
        previous,rise,_,q,_ = terrain.support(d)
        # High-confidence step faces only. Fade back to the 5-7 cm prior.
        u = min(1.,(face-.072)/.006,max(0.,(rise-.069)/.008),q*1.6)
        if not u:
            return t,g
        repeated = max(0.,min(1.,(previous-.015)/.035))
        gap = np.clip((obs[2]-1.)*8.,-1.,1.) if obs[2]>0. else 0.
        self.cues.append((terrain.travel+d,u))
        a = u*interpolate(self.eight,.625+obs[0]/5.)
        offset = (1.-repeated)*a[[0,2]]+repeated*a[[1,3]]
        offset[1] += gap*a[13]
        return np.clip(t+offset,.070,.300),g*(1.+a[4:6])

    def drive(self,terrain,cmd,speed,action):
        action = super().drive(terrain,cmd,speed,action)
        if not self.cues:
            return action
        load = 0.
        for x,u in self.cues:
            d = x-terrain.travel
            load = max(load,u*min(1.,(.53-d)/.16,(d+.45)/.20))
        if not load:
            return action
        a = load*interpolate(self.eight,cmd)
        tilt = max(0.,min(1.,(self.imu[0]-.24)*2.))
        error = min(1.,max(-1.,(cmd-speed)*4.))
        front,rear = min(1.,max(0.,-action[1]*3)),min(1.,max(0.,-action[4]*3))
        # The supporting axle supplies traction while its opposite is airborne.
        push = a[6]+a[12]*error
        delta = a[7]*(rear-front)
        action[2] = np.clip(action[2]+push+delta,-5.,5.)
        action[5] = np.clip(action[5]+push-delta,-5.,5.)
        action[0] = np.clip(action[0]+a[8]*tilt+a[10]*front,-.25,.25)
        action[3] = np.clip(action[3]+a[14]*tilt+a[11]*rear,-.25,.25)
        action[1] = np.clip(action[1]-a[9]*tilt,-.40,.40)
        action[4] = np.clip(action[4]+a[15]*tilt,-.40,.40)
        return action
