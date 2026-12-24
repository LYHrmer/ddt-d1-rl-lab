"""Optical high-riser adjustments over the frozen D1 Recovery controller."""
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np
from .recovery_policy import Recovery

FILE=Path(os.environ.get('D1_SUMMIT_POLICY',Path(__file__).parent/'results/summit/policy.json'))
VERSION='D1-summit-v1'
KEYS=('front_entry','rear_entry','front_repeat','rear_repeat','front_gain','rear_gain',
      'exit_rear_lead','exit_rear_gain','short_rear','pitch_front','pitch_rear',
      'pitch_calf','pitch_rate','propulsion','shift','swing_hip','tracking','exit_push')
BOUND=np.array([.02,.024,.024,.025,.2,.24,.028,.22,.016,.18,.20,.13,.14,2.,2.,.12,3.,1.75])


def check(w):
    if w.shape!=BOUND.shape or not np.isfinite(w).all() or (np.abs(w)>BOUND+1.e-10).any():
        raise ValueError('Invalid high-riser policy')
    return w


def save(path,w):
    record=dict(version=VERSION,parameters=dict(zip(KEYS,check(w).tolist(),strict=True)))
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


@lru_cache(maxsize=4)
def load(path=FILE):
    data=json.loads(path.read_text())
    if data.get('version')!=VERSION or set(data.get('parameters',{}))!=set(KEYS):
        raise ValueError('Incompatible high-riser policy')
    return check(np.array([data['parameters'][k] for k in KEYS],float))


def ramp(x):
    return max(0.,min(1.,x))


class Balance(Recovery):
    def __init__(self,weights=None):
        super().__init__()
        self.w=load() if weights is None else check(weights)
        self.phases=[]

    def reset_edges(self):
        self.events.clear()
        self.phases.clear()

    def plan(self,terrain,visible,d,trigger,gain):
        t,g=super().plan(terrain,visible,d,trigger,gain)
        face=next(h for x,h in visible if x==d)
        if not .073<face<=.125:
            return t,g
        previous,rise,following,confidence,_=terrain.support(d)
        u=min(ramp((face-.073)/.005),ramp((rise-.071)/.006),ramp(confidence*1.6))
        if not u:
            return t,g
        # Detect the landing from the next support patch and optical
        # neighbours. Neither the step count nor the goal is available here.
        repeat=ramp((previous-.015)/.04)
        successor=max((h for x,h in visible if .16<x-d<.46),default=0.)
        exit_weight=repeat*ramp((.045-max(successor,following))/.030)
        gap=min((d-x for x,h in visible if .16<d-x<.46),default=.30)
        short=max(-1.,min(1.,(.30-gap)/.018))
        a=self.w
        lead=(1.-repeat)*a[:2]+repeat*a[2:4]
        lead[1]+=exit_weight*a[6]+short*a[8]
        scales=a[4:6].copy()
        scales[1]+=exit_weight*a[7]
        self.phases.append((terrain.travel+d,u,exit_weight))
        return np.clip(t+u*lead,.070,.300),g*(1.+u*scales)

    def drive(self,terrain,body,speed,action):
        y=super().drive(terrain,body,speed,action)
        if not self.phases:
            return y
        self.phases=[p for p in self.phases if p[0]-terrain.travel>-.56]
        load=exit_load=0.
        for x,u,end in self.phases:
            d=x-terrain.travel
            load=max(load,u*min(1.,(.54-d)/.16,(d+.49)/.19))
            exit_load=max(exit_load,u*end*min(1.,(.18-d)/.18,(d+.46)/.17))
        if not load:
            return y
        a=self.w
        nose=ramp(-float(body[3])*.5)
        rate=max(-1.,min(1.,-float(body[4])*1.7))
        lag=max(-1.,min(1.,(float(body[0])-speed)*4.))
        front,rear=ramp(-y[1]*3.),ramp(-y[4]*3.)
        # The other axle pushes when one axle is commanded into swing.
        push=load*(a[13]+a[16]*lag)+exit_load*a[17]
        shift=load*a[14]*(rear-front)
        y=y.copy()
        y[2::3]=np.clip(y[2::3]+[push+shift,push-shift],-5.,5.)
        y[0]=np.clip(y[0]+load*(a[9]*nose+a[15]*front),-.25,.25)
        y[3]=np.clip(y[3]+load*(a[10]*nose+a[12]*rate),-.25,.25)
        y[4]=np.clip(y[4]+load*a[11]*nose,-.40,.40)
        return y
