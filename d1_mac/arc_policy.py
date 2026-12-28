"""Causal option policy. Only the camera frontend touches a simulated plant."""
import math
import json
from functools import lru_cache
import numpy as np
from .orbit_policy import Orbit, observe, model, fixed, values, ROOT as PRIOR
from .jump_vision import _rays, _expose, T_BODY_CAMERA

ROOT=PRIOR.parent/'arc'
GRID=_rays(np.arange(8,640,8)[:,None],np.arange(0,168,4))
MOVES=('roll','step','jump','left','right')


def optical(p,v):
    cam=p.d.body('d435')
    rot=cam.xmat.reshape(3,3)
    z=_expose(p,cam.xpos,rot,GRID)
    body=p.d.xmat[p.b].reshape(3,3)
    yaw=math.atan2(body[1,0],body[0,0])
    c,s=math.cos(yaw),math.sin(yaw)
    level=np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
    cloud=level@body@T_BODY_CAMERA+np.einsum('...j,kj->...k',GRID,level@rot)*z[...,None]
    x,y,h=cloud.reshape(-1,3).T
    # Returns less than 24 cm below the IMU. Exclude the measured strip.
    dx=x-v['distance']
    out=[]
    for side in (1,-1):
        lane=side*(y-v['lateral'])
        for lo,hi in ((-.75,1.12),(1.12,2.55)):
            valid=(dx>=lo)&(dx<hi)&(h>-.24)&(lane>.5)&(lane<2.3)
            out.append(round(float(lane[valid].min(initial=2.3)),3))
    return out


@lru_cache(None)
def weights(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def infer(layers,x):
    for i,(w,b) in enumerate(layers):
        x=np.array(w)@x+b
        if i+1<len(layers):
            x=np.tanh(x)
    return float(x[0])


def drift(y,yaw,vy):
    return [abs(y)*10,abs(y+2.7*yaw)*10,abs(y+1.8*vy)*10,abs(yaw)*30]


def features(obs,side,blind=False):
    n,f=obs[19+2*side:21+2*side]
    h,d,w=obs[:3]
    return [(n-1.45)*1.6,0. if blind else (f-1.45)*1.6,w-1.3,
            (h-.1)*3,d,obs[4]*(1-2*side),obs[6]-.6]


def tail_features(z):
    y,yaw,vy,speed=z
    return [(y-1.26)*3,abs(yaw)*30,abs(vy)*6,speed-.6]


class Arc(Orbit):
    arc=True
    def __init__(self,arm='arc',plan=None):
        super().__init__()
        self.arm=arm
        self.plan=plan
        self.approaches=[]
        self.remaining=0
        self.recovering=False
        self.turn=None
        self.net=weights(arm if arm in ('short','blind','easy') else 'arc') if plan is None else None

    def align(self,state):
        if self.plan is not None:
            align=self.plan[0]
        elif self.arm=='off':
            align=False
        elif self.arm in ('fixed','rule','around'):
            align=max(drift(*state)[:2])>self.net['threshold']
        else:
            align=infer(self.net['align'],drift(*state))>0
        return bool(align)

    def pace(self,z):
        if self.plan is not None:
            return self.plan[2]
        if self.arm in ('fixed','rule','around'):
            return 2 if tail_features(z)[0]>=self.net['cutoff'] else 0
        head=self.net['slow']
        return 2 if head and infer(head,tail_features(z))>0. else 0

    def measure(self,p,c,velocity,rot):
        self.yaw=math.atan2(rot[1,0],rot[0,0])
        self.vy=float(velocity[1])
        if c.ticks==21 and not c.skill and c.view:
            self.space=optical(p,c.view)

    def trim(self,odom):
        return .14,float(np.clip(-2.1*odom[1]-.32*self.vy,-.18,.18)),0.

    def control(self,c,x,y,r,speed,travel):
        c.odom=travel
        self.recovering=False
        if c.phase in ('done','aborted') or c.skill or x<=0 or y or r:
            return super().command(c,None,x,y,r,speed,travel)
        pos=float(travel[1])
        if not c.ticks:
            if self.turn is not c:
                self.turn=c
                state=[pos,self.yaw,self.vy]
                align=self.align(state)
                self.approaches.append(dict(state=state,align=bool(align)))
                self.remaining=65 if align else 0
            if self.remaining:
                self.remaining-=1
                self.recovering=True
                return 'recenter'
            self.entry=speed
        if c.ticks<21:
            return 'scan'
        v=c.view
        if not v or v['clipped']:
            c.abort()
            return None
        obs=observe(v,speed,self.imu,self.loads,self.prior,self.entry,self.previous)
        obs.extend([*self.space,pos,self.yaw,self.vy])
        a=self.choose(obs)
        self.previous=min(3,a)
        self.events.append(dict(obs=obs,a=a))
        if a>=3:
            sign=1 if a==3 else -1
            target=pos+v['lateral']+sign*(v['width']/2+.63)
            self.bypass=(float(c.centre),target,float(v['depth']))
            return 'detour'
        return MOVES[a]

    def choose(self,obs):
        if self.plan is not None and len(self.events)==(self.plan[3] if len(self.plan)>3 else 0) and self.plan[1]!=-1:
            return self.plan[1]
        q=values(obs[:19],model())
        a=int(q.argmax())
        if self.arm in ('fixed','rule','matched'):
            a=fixed(obs,model()['limits'])
        if self.arm=='around':
            a=3
        if a!=3:
            return a
        near=3+int(obs[4]>=0.)
        if self.plan is not None or self.arm in ('shared','fixed','around'):
            return near
        if self.arm in ('rule','matched'):
            gap=[min(obs[19+i]+self.net["far"],obs[20+i]) for i in (0,2)]
            return 3+int(gap[1]>gap[0]) if abs(gap[0]-gap[1])>self.net['margin'] else near
        bids=[infer(self.net['route'],features(obs,i,self.arm=='blind')) for i in range(2)]
        return 3+int(bids[1]>bids[0]) if abs(bids[0]-bids[1])>self.net['deadband'] else near

    def arbitrate(self,c,plan,x,y,r,speed):
        if self.recovering:
            self.active('avoid')
            return x,y,r
        if self.bypass and c and x>0 and not y and not r:
            centre,target,depth=self.bypass
            e=self.events[-1]
            if centre-c.odom[0]<-(.86+depth*.5):
                if 'return' not in e:
                    z=[abs(float(c.odom[1])),self.yaw,self.vy,speed]
                    brisk=self.pace(z)
                    e.update(tail=z,**{'return':brisk})
                if e['return'] and abs(c.odom[1])>=.032:
                    self.active('avoid')
                    return min(x,.28 if e["return"]==1 else .13),float(np.clip(-c.odom[1]*1.35,-.18,.18)),0.
        return super().arbitrate(c,plan,x,y,r,speed)
