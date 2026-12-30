"""Frozen packet contract shared by recording, recurrent fitting and deployment."""
import numpy as np
from .kite_input import sensed

def packet(a,pos,v,r,g,q,dq,active):
    x=sensed(a,pos,v,r,g,q,dq)
    if not a.track:x[6:12]=0.
    b=a.beams
    k=a.tick
    context=[active, bool(a.track), a.verified, len(a.seen)*.2,
        len(a.preview)*.25,(a.preview[-1][1]-pos-2.) if a.preview else 0.,
        (b[-1][1]-pos-2.) if b else 0.,(b[-1][2]-.1)*16 if b else 0.,
        (b[-1][3]-.14)*10 if b else 0.,(k-b[-1][0])*.1 if b else 1.6,
        a.signal*.2, a.brake_bias, a.reduce, r[3]*18, g[2], a.memory[2]]
    return np.clip(np.concatenate([x,context,a.last]),-1.6,1.6)

def boundary(v,x):
    z=v-2.1
    return [1.,z,z*z,v*x[6],x[7],x[8],x[11],x[37],x[0]]
