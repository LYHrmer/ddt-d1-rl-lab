"""Third decision at the measured start of the turn. No future scene information."""
from functools import lru_cache
import json
from .tack_policy import Tack,ROOT as BASE,ACTIONS
from .arc_policy import infer

ROOT=BASE.parent/'tack_trim'
CAPS=(0.,.028,.037,.044)


def features(e,x,pos,vy,speed,yaw):
    z=e['z']
    side=1 if e['a']==3 else -1
    # Camera and wheel distance to the observed inner corner in the travel frame.
    dx=z[1]-x
    dy=abs(pos)-z[2]
    rate=max(.04,e['brake'])
    return [max(-2.,min(2.,(dx-.57)*6)),max(-2.,min(2.,(dy+.08)*3)),
            max(-2.,min(2.,(dx-.42-max(0.,dy+.09)*rate/.17)*6)),
            (x-z[0]-.37)*18,(speed-.1)*6,side*vy*2,side*yaw*20,(z[0]-.45)*2,
            (e['amplitude']-.315)*40,(z[3]-.68)*4]


@lru_cache(None)
def policy():
    return json.loads((ROOT/'policy.json').read_text())


def select(x,mode):
    if mode in ('fixed','crawl','open'):
        return 0
    net=policy()
    if mode in ('rule','matched'):
        j,sign,t,i=net['rule']
        return i if sign*x[j]>=t else 0
    vals=[sum(infer(w,x) for w in m)/len(m) for m in net['arms']]
    j=max(range(len(vals)),key=vals.__getitem__)
    return j+1 if vals[j]>net['cut'] else 0


def observation(e):
    # Nominal switch distance, measured velocity, yaw and lateral displacement.
    pos,yaw,vy,speed=e['tail']
    return features(e,e['gate'],pos,vy,speed,yaw)


def eligible(f):
    return f[2]<.85 and f[1]>-.98


class Trim(Tack):
    def __init__(self,mode='tack',force=None):
        super().__init__(mode)
        self.force=force

    def arbitrate(self,c,plan,x,y,r,speed):
        vx,vy,w=super().arbitrate(c,plan,x,y,r,speed)
        if not(self.bypass and self.turning and c and x>0 and not y and not r):
            return vx,vy,w
        e=self.events[-1]
        if 'tail' not in e:
            return vx,vy,w
        pos=float(c.odom[1])
        if getattr(self,'unmodified',None) is e:
            return vx,vy,w
        if 'trim' not in e:
            f=features(e,float(c.odom[0]-self.bypass[0]),pos,self.vy,speed,self.yaw)
            if self.force is None:
                f=observation(e)
            arm=self.force if self.force is not None else select(f,self.mode_name) if eligible(f) else 0
            if not arm and self.force is None:
                self.unmodified=e
                return vx,vy,w
            e.update(trim=arm,feedback=f)
        cap=CAPS[e['trim']]
        if cap and abs(pos)>max(.15,e['z'][2]-.36):
            vx=min(vx,cap)
        return vx,vy,w
