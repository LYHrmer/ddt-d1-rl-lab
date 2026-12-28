"""Sail. A camera-referenced bypass corridor and a learned action-value residual."""
import math,json
from functools import lru_cache
import numpy as np
from .arc_policy import infer,Arc,ROOT as OLD,GRID,_expose,T_BODY_CAMERA

ROOT=OLD.parent/'sail'


@lru_cache(None)
def network():
    return json.loads((ROOT/'policy.json').read_text())


def profile(p,v):
    """Binned polar returns in the level frame, relative to the optical face."""
    cam=p.d.body('d435')
    rot=cam.xmat.reshape(3,3)
    z=_expose(p,cam.xpos,rot,GRID)
    body=p.d.xmat[p.b].reshape(3,3)
    yaw=math.atan2(body[1,0],body[0,0])
    c,s=math.cos(yaw),math.sin(yaw)
    level=np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
    cloud=level@body@T_BODY_CAMERA+np.einsum('...j,kj->...k',GRID,level@rot)*z[...,None]
    x,y,h=cloud.reshape(-1,3).T
    dx=x-v['distance']
    dy=y-v['lateral']
    high=h>-.24
    core=high&(np.abs(dy)<.32)&(dx>.22)&(dx<1.58)
    tail=round(float(dx[core].max(initial=0.)),3)
    out=[tail]
    for side in (1,-1):
        lane=side*dy
        valid=high&(dx>.42)&(dx<2.65)&(lane>.44)&(lane<2.45)
        out.extend([round(float(dx[valid].min(initial=2.65)),3),round(float(lane[valid].min(initial=2.45)),3)])
        for lo,hi in ((-.6,.48),(.48,1.12),(1.12,1.56),(1.56,2.03),(2.03,2.62)):
            hits=high&(dx>=lo)&(dx<hi)&(lane>.40)&(lane<2.45)
            a=lane[hits]
            out.extend((round(float(a.min(initial=2.45)),3),round(float(a.max(initial=0.)),3)))
    return out


class Sail(Arc):
    stabilize=True
    def __init__(self,arm='sail',side=None):
        super().__init__(arm if arm in ('rule','matched') else 'arc')
        self.variant=arm
        self.force_side=side
        self.stabilize=arm!='free'

    def measure(self,p,c,velocity,rot):
        super().measure(p,c,velocity,rot)
        if c.ticks==21 and not c.skill and c.view:
            self.sweep=profile(p,c.view)

    def control(self,c,x,y,r,speed,travel):
        n=len(self.events)
        request=super().control(c,x,y,r,speed,travel)
        if len(self.events)>n:
            e=self.events[-1]
            e['sweep']=self.sweep
            if self.bypass:
                centre,target,depth=self.bypass
                rear=self.sweep[0] if self.variant!='early' else 0.
                # Preserve the side waypoint until the chassis has cleared
                # the observed downstream face, including the rear linkage.
                gate=max(.86+depth/2,rear+.66)
                e['gate']=gate
                self.bypass=(centre,target,2*(gate-.86))
        return request

    def pace(self,z):
        return super().pace(z) if self.force_side is None and not self.sweep[0] and sum(lanes(self.sweep))==1 else 2

    def choose(self,obs):
        action=super().choose(obs)
        if self.force_side is not None and len(self.events)==self.force_side[0]:
            return self.force_side[1]
        if action>=3 and self.force_side is None and self.variant!='prior' and all(lanes(self.sweep)):
            return select(obs,self.sweep,network(),self.variant)
        return action


def lanes(s):
    # High central blockers can be visible in both sectors. Only count
    # returns extending beyond the central strip.
    return [max(s[j+3:j+12:2])>.90 for j in (1,13)]


def features(o,s,i):
    j=1+12*i
    x,y=s[j:j+2]
    side=1-2*i
    width=o[2]/2+.63
    gate=max(.86+o[1]/2,s[0]+.66)
    offset=o[4]*side
    return [(x-gate-.6)*1.7,(y-width)*2,offset*9,(width-1.3)*3,(o[6]-.6)*3,
            (gate-1)*3,(o[1]-.08)*4]+[min(1.,(z-width)*1.6) for z in s[j+2:j+12:2]]


def gap(o,s,i,par):
    # Signed clearance to a piecewise linear approximation to the swept path.
    j=1+12*i
    delay,slope,bias,cap=par
    gate=max(.86+o[1]/2,s[0]+.66)
    x,y=s[j:j+2]
    return y+min(cap,max(0.,x-gate-delay)*slope)+bias*o[4]*(1-2*i)


def select(o,s,net,arm):
    if arm in ('rule','matched'):
        bids=[gap(o,s,i,net['par']) for i in (0,1)]
    else:
        bids=[sum(infer(w,features(o,s,i)) for w in net['heads'][arm if arm=='short' else 'long']) for i in (0,1)]
    return 3+int(bids[1]>bids[0])
