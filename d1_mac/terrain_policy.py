"""Continuous changes to D1 swing and traction based on observed risers."""
from pathlib import Path

import numpy as np

from .curriculum_balance import Balance

BASELINE = Path(__file__).parent/'results/curriculum/refine/final.npz'
VERSION = 'D1-swing-traction-v1'
FEATURES = ('bias','speed','speed_squared','approach','departure','short_before',
            'short_after','pitch','lag')
ACTIONS = ('lead_front','lead_rear','gain_front','gain_rear','push','tracking','damping')
SHAPE = (3,len(ACTIONS),len(FEATURES))
SCALE = np.array([.026,.033,.31,.28,3.,5.,3.])
CENTRES = np.array([.060,.070,.080])


def validate(w):
    if w.shape!=SHAPE or not np.isfinite(w).all():
        raise ValueError('Invalid swing and traction parameters')
    return w


def save(path,w):
    with np.load(BASELINE,allow_pickle=False) as data:
        np.savez(path,**dict(data),traction=validate(w),traction_version=VERSION)


def basis(height):
    """Adjacent heights interpolate, taller faces reuse the final basis."""
    return np.maximum(0.,1.-abs(CENTRES-np.clip(height,.06,.08))/.01)


def features(obs,speed):
    v = np.clip(obs[0]/.875,-1.,1.)
    gaps = obs[2:4]
    near = np.where(gaps>0.,np.clip((gaps-1.)*8.,-1.,1.),0.)
    return np.array([1.,v,v*v-.5,float(gaps[0]==0.),float(gaps[1]==0.),
                     *near,obs[5],np.clip((.625+obs[0]*.2-speed)*5.,-1.,1.)])


class Traction(Balance):
    def __init__(self,data):
        if str(data['traction_version'])!=VERSION:
            raise ValueError('Unsupported terrain policy')
        super().__init__(data['curriculum'],str(data['curriculum_version']),data['balance'],
                         str(data['balance_version']),embedded=data['continuous'])
        self.weights = validate(data['traction'])
        self.events = []
        self.adapting = False

    def plan(self,terrain,edges,d,obs,trigger,gain):
        t,g = super().plan(terrain,edges,d,obs,trigger,gain)
        face = next(h for x,h in edges if x==d)
        # Reject unsupported or contradictory measurements. The nearest vertical
        # face is less sensitive to terrain behind a short tread than the grid.
        if not .055 < face <= .125:
            return t,g
        _,rise,_,q,skew = terrain.support(d)
        trust = q*max(0.,1.-abs(rise-face)/.016)*max(0.,1.-skew/.025)
        u = trust*min(1.,(face-.055)/.005)
        if not u:
            return t,g
        self.adapting = True
        x = features(obs,self.speed)
        a = u*SCALE*np.tanh(basis(.8*face+.2*rise) @ (self.weights@x))
        self.events.append((terrain.travel+d,a[4:]))
        return np.clip(t+a[:2],.08,.255),g*(1.+a[2:4])

    def drive(self,terrain,cmd,speed,action):
        action = super().drive(terrain,cmd,speed,action)
        if not self.events:
            return action
        # Only the closest phase drives a given axle, even on short treads.
        # Load the supporting wheels while the opposite pair is in swing.
        lag = np.clip((cmd-speed)*4.,-1.,1.)
        rate = np.clip(self.imu[1],-1.,1.)
        base = action[2],action[5]
        best = [0.,0.]
        for pos,(push,track,damp) in self.events:
            dist = pos-terrain.travel
            for j,offset in enumerate((-.15,.215)):
                phase = 1.-abs(dist-offset)/.18
                if phase>best[j]:
                    best[j] = phase
                    change = push+track*lag+(1.-2*j)*damp*rate
                    action[2+3*j] = np.clip(base[j]+phase*change,-5.,5.)
        return action


def enable_grade(source,target):
    """Opt in to the camera-based ramp controller only at integration time."""
    with np.load(source,allow_pickle=False) as data:
        if str(data['traction_version'])!=VERSION:
            raise ValueError('Unknown traction controller')
        validate(data['traction'])
        np.savez(target,**dict(data),grade_version='D1-grade-v1')


if __name__=='__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('target',type=Path)
    args = p.parse_args()
    enable_grade(args.source,args.target)
