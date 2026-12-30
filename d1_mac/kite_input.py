"""Shared measured feature map for recording demonstrations and closed-loop inference."""
import numpy as np
from .flux_policy import clip

SCALE=np.array([.22,.36,10.,.22,.36,10.])

def sensed(a,pos,v,r,g,q,dq):
    goal=a.goal
    dx=a.motion(0.)-pos
    x=[(goal-2.1)*4.,(goal-v)*5.,-r[6]*9.,g[1]*.38,r[7]*10.,g[0]*.38,
       a.relief,a.velocity*2.,a.acc*.45,dx,(a.motion(.42)-pos-goal*.42)*1.5,
       clip((a.motion(.56)-pos-.6*goal)*5.)]
    for j in (0,8):
        x.extend([((q[j+1]+q[j+5])*.5-.8)*4.,((q[j+2]+q[j+6])*.5+1.5)*2.6,
                  (dq[j+1]+dq[j+5])*.045,(dq[j+2]+dq[j+6])*.027,
                  ((dq[j+3]+dq[j+7])*.5-goal*13.79)*.085])
    return np.clip(x,-1.6,1.6)

def encode(cmd,goal):
    d,l,_=cmd
    return np.array([x for i in (0,1) for x in
                     (*l[2*i:2*i+2,1:].mean(axis=0),d[3*i+2]-13.79*goal-.4)])/SCALE
