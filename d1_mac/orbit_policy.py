"""Orbit. Four common motion options at camera decision epochs."""
from functools import lru_cache
import math
import json
import numpy as np
from .sense_policy import LocalPolicy, option
from .sense_estimator import ROOT as PRIOR

ROOT=PRIOR.parent/'orbit'
ACTIONS=('roll','step','jump','detour')
FIELDS=('height','depth','width','distance','lateral','landing_clear','speed',
        'roll','pitch','pitch_rate','support','balance','skew','load_change',
        'entry_speed','last_roll','last_step','last_jump','last_detour')
VERSION='orbit-1'


def observe(view,speed,imu,load,prior,entry,previous):
    f,r=sum(load[:2]),sum(load[2:])
    total=f+r
    return [view['height'],view['depth'],view['width'],view['distance'],view['lateral'],
            float(view['landing']=='clear'),float(speed),math.atan2(imu[7],imu[8]),
            math.asin(max(-1.,min(1.,-imu[6]))),float(imu[4]),total,(f-r)/(total+50.),
            (load[0]+load[2]-load[1]-load[3])/(total+50.),total-prior,float(entry),
            *[float(i==previous) for i in range(4)]]


@lru_cache(None)
def model():
    d=json.loads((ROOT/'policy.json').read_text())
    if d['version']!=VERSION or d['fields']!=list(FIELDS) or d['actions']!=list(ACTIONS):
        raise ValueError('Incompatible Orbit policy')
    return d


def values(obs,net,risk=.5):
    x=np.clip((np.asarray(obs)-net['mean'])/net['std'],-5.,5.)
    outputs=[]
    for layers in net['ensemble']:
        h=x
        for i,(w,b) in enumerate(layers):
            h=np.einsum('ij,...j->...i',np.asarray(w),h)+b
            if i+1<len(layers):
                h=np.tanh(h)
        logits,value=np.split(h,2,axis=-1)
        outputs.append((value+1.)/(1.+np.exp(-np.clip(logits,-60.,60.)))-1.)
    return np.mean(outputs,axis=0)-risk*np.std(outputs,axis=0)


def fixed(obs,limits=(.025,.085,.12,.085)):
    h,d=obs[:2]
    low,mid,high,long=limits
    if not obs[5] or h>high or d>long:
        return 3
    return 0 if h<=low else 1 if h<=mid else 2


class Orbit(LocalPolicy):
    """The controller only receives optical geometry, odometry, encoders and IMU."""
    def __init__(self,actor=None):
        super().__init__()
        self.actor=actor
        self.previous=-1
        self.events=[]
        self.bypass=None
        self.prior=0.

    def sample(self,packet,orientation,initial_speed):
        self.imu=packet.imu
        self.prior=sum(self.loads)
        return super().sample(packet,orientation,initial_speed)

    def command(self,c,hint,x,y,r,speed,travel):
        c.odom=travel
        if c.global_route and c.phase in ('','done','aborted'):
            return 'scan' if hint=='scan' else None
        if c.phase in ('done','aborted'):
            return None
        if c.skill:
            return c.skill
        if not c.ticks:
            self.entry=speed
        if x<=0 or y or r:
            return 'detour' if c.phase=='scan' else None
        if c.ticks<21:
            return 'scan'
        v=c.view
        if not v or v['clipped']:
            c.abort()
            return None
        obs=observe(v,speed,self.imu,self.loads,self.prior,self.entry,self.previous)
        if self.actor=='sense':
            mode=option(v,speed)
            a=('roll','stairs','jump','avoid').index(mode)
            if not obs[5] or (a==2 and (sum(self.loads)<65. or v['height']>.12 or v['depth']>.085)):
                a=3
        elif self.actor is None:
            a=int(values(obs,model()).argmax())
        else:
            a=int(self.actor(obs))
        self.previous=a
        self.events.append(dict(obs=obs,a=a))
        if a==3 and not c.global_route:
            sign=-1. if v['lateral']>=0 else 1.
            offset=travel[1]+v['lateral']+sign*(v['width']/2.+.63)
            self.bypass=(float(c.centre),float(offset),float(v['depth']))
        return ACTIONS[a]

    def arbitrate(self,c,plan,x,y,r,speed):
        if self.bypass and c:
            if x<=0 or y or r:
                self.active('stop' if not any((x,y,r)) else 'avoid')
                return x,y,r
            centre,offset,depth=self.bypass
            dx=centre-c.odom[0]
            crossed=dx<-(.86+depth*.5)
            gap=(0. if crossed else offset)-c.odom[1]
            if crossed and abs(gap)<.032:
                self.bypass=None
            else:
                # Learned vector gait tracks one side waypoint and returns
                # to the approach line. All four decision arms use this law.
                self.active('avoid')
                vx=min(.70,x)
                if crossed:
                    vx=min(vx,.21)
                elif dx>.45 and abs(gap)>.105:
                    vx=min(vx,max(.10,(dx-.52)*.157/abs(gap)))
                lateral=max(-.18,min(.18,gap*1.35))
                return vx,lateral if abs(gap)>.020 else 0.,0.
        return super().arbitrate(c,plan,x,y,r,speed)
