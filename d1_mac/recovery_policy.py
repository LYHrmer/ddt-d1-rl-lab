"""Inertial alignment and local, depth-conditioned axle transfer residuals."""
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np

FILE=Path(os.environ.get('D1_RECOVERY_POLICY',Path(__file__).parent/'results/recovery/policy.json'))
VERSION='D1-recovery-v1'
ALIGN=('heading','damping','steer_limit','deadband')
AXLE=('front_entry','front_follow','rear_entry','rear_follow','front_gain','rear_gain',
      'pitch_hip','pitch_knee','wheel_bias','load_transfer','speed_feedback','gap')
LIMIT=np.array([.025,.030,.030,.034,.22,.22,.12,.10,2.,2.,3.,.016])
N=len(AXLE)


def validate(a,t):
    if (a.shape!=(4,) or t.shape!=(2,N) or not np.all(np.isfinite(a)) or not np.all(np.isfinite(t))
        or np.any(a<[60.,0.,2.,0.]) or np.any(a>[580.,15.,8.,.035]) or np.any(abs(t)>LIMIT+1.e-10)):
        raise ValueError('Invalid alignment or axle policy')
    return a,t


def save(file,a,t):
    validate(a,t)
    record=dict(version=VERSION,alignment=dict(zip(ALIGN,a.tolist(),strict=True)),
                transfer=[dict(zip(AXLE,x.tolist(),strict=True)) for x in t])
    file.parent.mkdir(exist_ok=True,parents=True)
    file.write_text(json.dumps(record,allow_nan=False,indent=2)+'\n')


@lru_cache(maxsize=3)
def load(file=FILE):
    r=json.loads(file.read_text())
    if (r['version']!=VERSION or set(r['alignment'])!=set(ALIGN)
        or any(set(row)!=set(AXLE) for row in r['transfer'])):
        raise ValueError('Unsupported recovery policy')
    return validate(np.array([r['alignment'][k] for k in ALIGN],float),
                    np.array([[row[k] for k in AXLE] for row in r['transfer']],float))


class Recovery:
    def __init__(self,weights=None):
        self.a,self.t=load() if weights is None else validate(*weights)
        self.events=[]

    def trim(self,original,yaw,rate,visible):
        # At the first approach to a tread, fade back to the original steering
        # law so an unloaded axle is not asked to make a sharp correction.
        k,c,limit,band=self.a
        err=min(1.,max(0.,(abs(yaw)-band)/.012))
        if not err:
            return original
        u=err*min((max(0.,min(1.,(x-.42)/.32)) for x,h in visible if h>.038 and x>-.35),default=1.)
        return original+u*(max(-limit,min(limit,-yaw*k-rate*c))-original)

    def plan(self,terrain,visible,d,trigger,gain):
        h=next(h for x,h in visible if x==d)
        if not .063<h<=.125:
            return trigger,gain
        # Optical face height, local separation and support estimate only.
        u=min(1.,(h-.063)/.006)
        high=min(1.,max(0.,(h-.071)/.008))
        a=u*((1.-high)*self.t[0]+high*self.t[1])
        previous=terrain.support(d)[0]
        repeat=min(1.,max(0.,(previous-.015)/.035))
        prior=max((x for x,_ in visible if x<d-.12),default=d-.3)
        gap=max(-1.,min(1.,(d-prior-.30)/.018))
        offset=(1.-repeat)*a[[0,2]]+repeat*a[[1,3]]
        offset[1]+=a[11]*gap
        self.events.append((terrain.travel+d,a))
        return np.clip(trigger+offset,.070,.300),gain*(1.+a[4:6])

    def drive(self,terrain,body,speed,action):
        if not self.events:
            return action
        self.events=[e for e in self.events if e[0]-terrain.travel>-.55]
        load=0.
        for pos,w in self.events:
            d=pos-terrain.travel
            gate=min(1.,(.54-d)/.15,(d+.48)/.18)
            if gate>load:
                load=gate
                a=w
        if load<=0.:
            return action
        tilt=load*min(1.,max(-1.,float(body[3])*.55+float(body[4])*.6))
        lag=min(1.,max(-1.,(float(body[0])-speed)*4.))
        shift=load*a[9]*min(1.,max(-1.,(action[1]-action[4])*3.))
        push=load*(a[8]+a[10]*lag)
        result=action.copy()
        result[2::3]=np.clip(action[2::3]+[push+shift,push-shift],-5.,5.)
        result[3]=np.clip(action[3]+tilt*a[6],-.25,.25)
        result[4]=np.clip(action[4]+tilt*a[7],-.40,.40)
        return result
