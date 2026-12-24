"""Front-load innovations attached to odometry bins, consumed only at rear preview."""
import json
import math
import os
from functools import lru_cache
from pathlib import Path
import mujoco as mj
import numpy as np
from .quad_policy import Quad,DX,WHEEL,clip

FILE=Path(os.environ.get('D1_TRACTION_POLICY',Path(__file__).parent/'results/traction/policy.json'))
VERSION='D1-traction-v1'
KEYS=('contact_gain','edge_gain','lead_front','lead_rear','lift_front','lift_rear',
      'slew','heading','yaw_rate','track','lateral','slip','push','shift','support')
INIT=np.array([.46,.36,.044,.002,.45,.04,.015,9.,1.4,10.,4.,4.,-.1,.001,.020])
LOW=np.array([.16,.06,-.025,-.03,-.2,-.8,-.01,-23.,-.6,-10.,-5.,-3.,-2.,-.008,-.05])
HIGH=np.array([.94,.95,.087,.05,1.7,1.,.05,40.,6.,46.,21.,22.,2.,.008,.09])
STD=np.array([.14,.17,.018,.014,.35,.3,.011,10.,1.2,10.,5.,5.,.65,.002,.02])


def observe(p):
    """Current contact sensor emulation, and FK hub height relative to the chassis."""
    d=p.d
    force=[0.]*4
    buf=np.empty(6)
    for i,c in enumerate(d.contact):
        if c.efc_address<0:
            continue
        a,b=c.geom
        if b in p.w:
            j,sign=p.w.index(b),1.
        elif a in p.w:
            j,sign=p.w.index(a),-1.
        else:
            continue
        mj.mj_contactForce(p.m,d,i,buf)
        force[j]+=max(0.,sign*float(c.frame[2::3] @ buf[:3]))
    return force,(d.geom_xpos[p.w,2]-d.xpos[p.b,2]+.3593).tolist()


def check(w):
    w=np.asarray(w,float)
    if w.shape!=INIT.shape or not (np.isfinite(w)&(LOW<=w)&(w<=HIGH)).all():
        raise ValueError('Invalid contact feedback weights')
    return w


def save(path,w):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(version=VERSION,parameters=dict(zip(KEYS,check(w).tolist(),strict=True))),
                               indent=2,allow_nan=False)+'\n')


@lru_cache(maxsize=4)
def load(path=FILE):
    data=json.loads(path.read_text())
    if data.get('version')!=VERSION or set(data['parameters'])!=set(KEYS):
        raise ValueError('Wrong contact feedback policy')
    return check([data['parameters'][k] for k in KEYS])


class Traction(Quad):
    def __init__(self,weights=None,*,feedback=True):
        super().__init__()
        self.a=tuple(map(float,load() if weights is None else check(weights)))
        self.feedback=feedback
        w=list(self.w)
        for k,i in enumerate((0,1,4,5,8,11,12,16,17)):
            w[i]+=self.a[k+2]
        self.w=tuple(w)

    def reset(self):
        super().reset()
        self.memory=({}, {})
        self.slip=0.
        self.skew=0.

    def sense(self):
        m=self.map
        a=self.a
        # IMU-level encoder heights minus the expected surface. Subtract
        # common chassis heave using the other loaded wheels as references.
        obs=[self.hubs[i]-m.sample(i%2,x) for i,x in enumerate(WHEEL)]
        for side,row in enumerate(self.memory):
            while row and next(iter(row))*DX<m.travel-.5:
                row.pop(next(iter(row)))
            if m.age>16:
                row.clear()
            if not self.feedback or self.force[side]<=20.:
                continue
            others=sorted(obs[i] for i in range(4) if i!=side and self.force[i]>20.)
            if not others:
                continue
            base=.5*(others[len(others)//2]+others[(len(others)-1)//2])
            key=math.floor((m.travel+WHEEL[side])/DX+.5)
            if key not in m.z[side]:
                continue
            # A loaded wheel on a partly occluded edge is less informative
            # than a wheel on a uniform top. Bound the effect of rotation.
            diff=clip(obs[side]-base,.030)
            high=max(m.sample(side,WHEEL[side]+d) for d in (-.08,0.,.08))
            low=min(m.sample(side,WHEEL[side]+d) for d in (-.08,0.,.08))
            gain=a[0]*min(1.,(self.force[side]-20.)/90.)
            if high-low>.018:
                gain*=a[1]
            new=clip(diff*gain,.016)
            row[key]=.45*row[key]+.55*new if key in row else new
        self.skew=clip((self.force[0]-self.force[1])/250.,1.) if self.feedback else 0.

    def surface(self,b,j,ax,lead):
        raw=[self.map.sample(j,x) for x in (ax,ax+lead*.5,ax+lead,ax-.045,ax-.09)]
        if not b:
            return max(raw[:4]),raw[-1]
        row=self.memory[j]
        vals=[]
        for x,v in zip((ax,ax+lead*.5,ax+lead,ax-.045,ax-.09),raw):
            k=math.floor((self.map.travel+x)/DX+.5)
            correction=.6*row.get(k,0.)+.2*(row.get(k-1,0.)+row.get(k+1,0.))
            vals.append(v+correction)
        top=max(vals[:4])
        self.correction[j]=top-max(raw[:4])
        return top,vals[-1]

    def step(self,depth,rot,gyro,speed,cmd,delta,velocity):
        legs,d,turn=super().step(depth,rot,gyro,speed,cmd,delta,velocity)
        lateral=float(-rot[1,0]*velocity[0]+rot[0,0]*velocity[1])/max(.25,math.hypot(rot[1,0],rot[0,0]))
        self.slip+=.28*(lateral-self.slip)
        a=self.a
        assist=min(1.,max(abs(v) for v in self.flex)*4.)
        d[2::3]=np.clip(d[2::3]+a[12]*assist,-5.,5.)
        # Reduce transient roll disturbance when one front wheel unloads.
        for j in (0,1):
            dleg=a[14]*self.skew*(1.-2*j)*assist
            legs[j+2,2]=clip(legs[j+2,2]-dleg,.4)
            legs[j+2,1]=clip(legs[j+2,1]+.5*dleg,.25)
        return legs,d,clip(turn-a[11]*self.slip+a[13]*250*self.skew*assist,5.)
