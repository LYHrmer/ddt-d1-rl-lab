"""Four wheel tracks from stereo depth, inertial velocity and gravity only."""
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import numpy as np
from .elevation import project

FILE=Path(os.environ.get('D1_QUAD_POLICY', Path(__file__).parent/'results/quad/policy.json'))
VERSION='D1-quad-v1'
KEYS=('front_lead','rear_lead','front_gain','rear_gain','front_peak','rear_peak',
      'hip_front','hip_rear','slew','roll','roll_rate','steer','damping','boost','drive','bank','track','lateral')
INIT=np.array([.125,.12,4.95,4.95,2.2,2.2,.50,.50,.058,.45,.02,28.,1.8,1.1,2.,.95,26.,5.])
LOW=np.array([.05,.05,2.,2.,0.,0.,.26,.26,.025,-1.5,-.09,8.,0.,-3.,-3.,.4,0.,0.])
HIGH=np.array([.23,.23,7.,7.,5.,5.,.76,.76,.13,1.7,.1,90.,7.,4.,6.,1.6,85.,30.])
STD=np.array([.028,.028,.65,.65,.86,.86,.06,.06,.016,.40,.03,10.,.8,.85,1.1,.19,14.,5.])
DX=.04
WHEEL=(.176,.176,-.201,-.201)


def check(w):
    w=np.asarray(w,float)
    if w.shape!=INIT.shape or not (np.isfinite(w)&(LOW<=w)&(w<=HIGH)).all():
        raise ValueError('Invalid D1 independent-leg parameters')
    return w


def save(path,w):
    data=dict(version=VERSION,parameters=dict(zip(KEYS,check(w).tolist(),strict=True)))
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


@lru_cache(maxsize=4)
def load(path=FILE):
    data=json.loads(path.read_text())
    if data['version']!=VERSION or set(data['parameters'])!=set(KEYS):
        raise ValueError('Wrong D1 leg policy')
    return check([data['parameters'][k] for k in KEYS])


def clip(x,b):
    return max(-b,min(b,x))


class Tracks:
    """Height strips in a local odometry frame. Keep estimates under the chassis."""
    def __init__(self):
        self.z=({}, {})
        self.travel=0.
        self.v=0.
        self.age=0

    def update(self,depth,rot,speed):
        self.travel+=.01*(speed+self.v)
        self.v=speed
        self.age+=1
        if self.age>16:
            self.z=({}, {})
        if depth is None:
            return
        x,y,h,ok=project(depth,-rot[2])
        ok &= (x>=.70)&(x<1.62)&(abs(abs(y)-.22)<.07)
        if ok.sum()<20:
            return
        self.age=0
        idx=np.floor((x[ok]+self.travel)/DX+.5).astype(int)
        start=int(idx.min())
        key=(idx-start)*2+(y[ok]<0)
        n=np.bincount(key)
        highest=np.full(len(n),-np.inf)
        np.maximum.at(highest,key,h[ok])
        points=[(int(k%2),int(k//2)+start,float(highest[k])) for k in np.flatnonzero(n>=2)]
        overlap=[self.z[j][i]-v for j,i,v in points if i in self.z[j]]
        if len(overlap)>=6:
            shift=float(np.median(overlap))
        else:
            shift=-float(np.median(h[ok]))
        for row in self.z:
            for i in list(row):
                if i*DX<self.travel-.65:
                    del row[i]
        for j,i,v in points:
            row=self.z[j]
            val=clip(v+shift,.105)
            row[i]=.3*row[i]+.7*val if i in row else val

    def sample(self,side,x):
        row=self.z[side]
        key=int(math.floor((self.travel+x)/DX+.5))
        return row.get(key,row.get(key-1,row.get(key+1,0.)))


class Quad:
    def __init__(self,weights=None):
        self.w=tuple(load() if weights is None else check(weights))
        self.reset()

    def reset(self):
        self.map=Tracks()
        self.force=[0.]*4
        self.hubs=[0.]*4
        self.correction=[0.,0.]
        self.flex=[0.]*4
        self.valid=[False]*4
        self.height=[0.]*4
        self.heading=None
        self.offset=0.

    def sense(self):
        pass

    def surface(self,b,j,ax,lead):
        m=self.map
        mid=m.sample(j,ax)
        ahead=m.sample(j,ax+lead)
        return max(mid,m.sample(j,ax+lead*.5),ahead,m.sample(j,ax-.045)),m.sample(j,ax-.09)

    def step(self,depth,rot,gyro,speed,cmd,delta,velocity):
        m,w=self.map,self.w
        m.update(depth,rot,speed)
        self.sense()
        yaw=math.atan2(rot[1,0],rot[0,0])
        if self.heading is None:
            self.heading=yaw
        error=math.remainder(yaw-self.heading,math.tau)
        vy=velocity[1]*math.cos(self.heading)-velocity[0]*math.sin(self.heading)
        self.offset+=float(vy)*.02
        roll=math.atan2(rot[2,1],rot[2,2])
        tilt=clip(w[9]*roll+w[10]*float(gyro[0]),.085)
        legs=np.zeros((4,3))
        effort=0.
        for i,ax in enumerate(WHEEL):
            b,j=divmod(i,2)
            # The forward reach includes anticipation of motor and contact delay.
            lead=w[b]+.085*(speed-.6)
            high,behind=self.surface(b,j,ax,lead)
            rise=max(0.,high-behind)
            self.valid[i]=round((m.travel+ax)/DX) in m.z[j]
            self.height[i]=high
            if abs(high)<.0025:
                high=0.
            if rise<.009:
                rise=0.
            target=high*w[2+b]*(w[15] if rise==0. else 1.)+w[4+b]*rise
            target+=(1.-2*j)*tilt
            self.flex[i]+=clip(clip(target,.4)-self.flex[i],w[8])
            legs[i,1]=clip(self.flex[i]*w[6+b],.25)
            legs[i,2]=-self.flex[i]
            effort=max(effort,abs(self.flex[i]))
        delta=delta.copy()
        push=w[13]*min(1.,effort*3.)+w[14]*clip(cmd-speed,.5)
        delta[2::3]=np.clip(delta[2::3]+push,-5.,5.)
        steer=-w[11]*error-w[12]*float(gyro[2])-w[16]*clip(self.offset,.15)-w[17]*float(vy)
        return legs,delta,clip(steer,5.)
