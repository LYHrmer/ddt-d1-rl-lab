"""Depth-conditioned velocity, support and lift selection at 50 Hz."""
from functools import lru_cache
import json
import math
import os
from pathlib import Path

import numpy as np

from .atec_bridge import T_BODY_CAMERA
from .elevation import PREVIEW_COLS, RAYS
from .vector_policy import clip

FILE=Path(os.environ.get('D1_FUSION_POLICY',Path(__file__).parent/'results/fusion/policy.json'))
VERSION='D1-fusion-1'
KEYS=('preview','offset','turn_gain','heading','yaw_gain','side_gain','sweep','pass_speed',
      'approach','release','recover','tread_speed','relief','blend','lookahead','hold','damping','front_lead','rear_lead')
INITIAL=(3.30,.660,.57,.24,2.15,.95,.19,1.02,.27,.80,.58,.61,.017,1.63,2.4,80.,3.,0.,0.)
LOW=(2.8,.54,.28,.15,1.3,.5,.125,.67,.18,.57,.43,.49,.009,1.05,1.45,20.,0.,-.020,-.020)
HIGH=(4.2,.80,.96,.38,3.2,1.7,.245,1.58,.48,.99,.84,.76,.034,2.55,3.10,120.,6.,.020,.020)


def save(path,w):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(version=VERSION,parameters=dict(zip(KEYS,map(float,w),strict=True))),
                               allow_nan=False,indent=2)+'\n')


@lru_cache(maxsize=4)
def load(path=FILE):
    record=json.loads(path.read_text())
    w=record.get('parameters',{})
    if record.get('version')!=VERSION or set(w)!=set(KEYS) or any(
            not a<=w[k]<=b for k,a,b in zip(KEYS,LOW,HIGH,strict=True)):
        raise ValueError('Invalid depth-conditioned policy')
    return tuple(w[k] for k in KEYS)


class Fusion:
    def __init__(self,weights=None):
        self.w=load() if weights is None else tuple(map(float,weights))
        self.x=self.y=0.
        self.tracks=[]
        self.until=self.align=-math.inf
        self.ground=False
        self.relief=0.
        self.last=self.command(0.,0.)

    def observe(self,depth,rot):
        # Same nine azimuths on CPU and WebAssembly. Ignore depth holes.
        z=depth[:,PREVIEW_COLS]
        z=np.where(np.isfinite(z),z,0.)
        points=(T_BODY_CAMERA+RAYS[:,PREVIEW_COLS]*z[:,:,None])@rot.T
        x,y,h=points.transpose(2,0,1)
        valid=(z>=.18)&(z<=5.)&(x>.48)
        tall=valid&(h>-.15)&(x<self.w[0])
        if tall.sum()>=5:
            near=float(x[tall].min())
            face=tall&(x<near+.05)
            # A flight can reach the camera horizon. Require a tall vertical
            # face in one depth slice, not the cumulative height of the steps.
            wall=valid&(np.abs(x-near)<.05)
            if face.sum()>=5 and np.ptp(h[wall])>.13:
                front=self.x+near
                centre=self.y+float(y[face].min()+y[face].max())*.5
                if not any(abs(t[0]-front)<.55 for t in self.tracks):
                    self.tracks.append((front,-1 if centre>=0. else 1))
                    self.tracks.sort()
        # A local floor estimate separates traversable relief from a wall.
        use=valid&(x<self.w[14])&(abs(y)<.48)&(h<-.17)
        if use.sum()>=12:
            heights=np.sort(h[use])
            self.relief=float(heights[int(.95*len(heights))]-heights[int(.10*len(heights))])
            if self.relief>self.w[12]:
                self.until=max(self.until,self.x+2.)

    def step(self,depth,rot,velocity,speed):
        self.x+=float(velocity[0])*.02
        self.y+=float(velocity[1])*.02
        if depth is not None:
            self.observe(depth,rot)
        self.last=self.command(math.atan2(rot[1,0],rot[0,0]),speed)
        return self.last

    def trim(self,yaw,rate):
        return clip(-self.w[15]*yaw-self.w[16]*rate,2.5)

    def command(self,yaw,speed):
        _,offset,kg,limit,kturn,ky,sweep,passing,kapproach,release,recover,tread,_,blend,_=self.w[:15]
        while self.tracks and self.tracks[0][0]+release<=self.x:
            self.tracks.pop(0)
            self.align=self.x+3.
        detected=bool(self.tracks)
        stage='cruise'
        forward=speed
        turn=lateral=0.
        if speed<=0.:
            stage='idle'
        elif detected or (self.x<self.align and not self.ground):
            stage='avoid' if detected else 'align'
            goal=self.tracks[0][1]*offset if detected else 0.
            err=goal-self.y
            heading=clip(kg*err,limit) if detected else clip(kg*err*min(1.,abs(err)*1.3),limit)
            turn=clip((heading-yaw)*kturn,.45)
            if detected:
                d=self.tracks[0][0]-self.x
                # Closing distance and remaining lateral error set the
                # approach speed. Allow rolling faster once in the clear.
                forward=min(speed,passing)
                if d>.12 and abs(err)>.14:
                    forward=min(forward,max(.25,(d-.26)*kapproach/abs(err)))
                if d>blend:
                    forward=min(speed,forward+(d-blend)*.48)
            else:
                forward=min(speed,recover)
            lateral=clip(clip(ky*err,sweep+.055)-forward*math.sin(yaw),sweep)
            if abs(lateral)<.045:
                lateral=0.
            if abs(turn)<.04:
                turn=0.
            if not detected and abs(yaw)<.018 and abs(err)<.12:
                self.align=-math.inf
                lateral=turn=0.
                stage='cruise'
        if speed>0. and stage=='cruise' and self.x<self.until:
            stage='terrain'
            forward=min(speed,tread)
        if speed>0.:
            self.ground=stage=='terrain'
        return dict(vx=forward,vy=lateral,yaw_rate=turn,detected=detected,terrain=self.ground,stage=stage)
