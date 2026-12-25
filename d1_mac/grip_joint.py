"""Jointly parameterized handoff timing and actuation for native stair ascent."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np

from .grip_brake import Transfer
from .grip_online import clip

ROOT = Path(__file__).parent/'results/grip_joint'
VERSION = 'joint-transfer-1'
LIMIT = np.array([.13,.24,3.8,.15,.32,3.8,.12,.18,3.,.13,.20,3.,.042,.041])


def context(obs):
    # The predecessor's latest observation plus the updated support forecast.
    cmd,speed,dv=obs[:3]
    f,r=obs[5:7]
    p,q,sigma=obs[-3:]
    return [cmd-speed,dv,(f-r)/(f+r+60.),(p-q)/(p+q+sigma+100.),
            obs[7],obs[8],sigma,obs[24],f+r,obs[9],obs[10],f,r,speed,p,q]


def enabled(rules,x):
    return any(all((x[j]<=cut)==le for j,cut,le in rule) for rule in rules)


@lru_cache(None)
def selector():
    return json.loads((ROOT/'selector.json').read_text())['rules']



def window(x,lead):
    return clip(1.-abs(x-lead)/.073)


@lru_cache(None)
def load():
    data=json.loads((ROOT/'policy.json').read_text())
    z=np.asarray(data['control'],float)
    if data['version']!=VERSION or z.shape!=(14,) or not (abs(z)<=LIMIT).all():
        raise ValueError('Invalid joint transfer')
    z.flags.writeable=False
    return z


class Joint(Transfer):
    def __init__(self,weights=None):
        super().__init__()
        self.rules = selector() if weights is None else None
        self.weights = load() if weights is None else weights

    def reset(self):
        super().reset()
        self.joint_gain = 0.
        self.handoffs = 0
        self.use_joint = None
        self.base_delta = None

    def step(self,body,speed,edges,delta,axle,force):
        out=super().step(body,speed,edges,delta,axle,force)
        self.base_delta=out
        self.joint_gain=0.
        cmd=body[0]
        if self.use_joint is None and self.braking>=.01:
            self.use_joint=True
        if cmd<=0 or cmd>=.60:
            return out
        dx=min((x for x,h in edges if -.18<x and .073<h<.125),default=1.)
        if dx>=.18:
            return out
        if self.use_joint is None:
            self.use_joint=self.rules is None or enabled(
                self.rules,context([*self.last,*self.support,self.uncertainty]))
        if not self.use_joint:
            return out
        # Interpolate predicted and current support depending on forecast precision.
        p,q=self.support
        f,r=sum(force[:2]),sum(force[2:])
        b=(p-q+.6*(f-r))/(p+q+self.uncertainty+.6*(f+r)+80.)
        v=max(-1.,min(1.,(cmd-speed)*4))
        a=self.weights
        launch=window(dx,.040+a[12]-.014*b)
        recover=window(dx,-.058+a[13]+.014*b)
        self.joint_gain=clip((.60-cmd)/.05)
        if not (launch or recover):
            return out
        self.handoffs+=1
        u,w=launch*(1.+.25*b),recover*(1.-.25*b)
        corr=u*a[:6]+w*a[6:12]
        corr[2]*=1.+.40*v
        corr[5]*=1.+.40*v
        return np.clip(out+self.joint_gain*corr,[-.25,-.40,-5.]*2,[.25,.40,5.]*2)
