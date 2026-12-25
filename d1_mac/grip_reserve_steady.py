"""Steady approach with filtered support and wheel-acceleration feedback."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np

from .grip_coord import Coordinated
from .grip_joint import context
from .grip_online import clip

ROOT=Path(__file__).parent/'results/grip_reserve_steady'
VERSION='steady-reserve-1'
LIMIT=np.array([.10,.16,2.8,.12,.18,2.8,3.,3.,3.,3.,.035,.035])
CAP=np.array([.25,.4,5.]*2)


@lru_cache(None)
def load_steady():
    policy=json.loads((ROOT/'policy.json').read_text())
    w=np.array(policy['action'],float)
    if policy['version']!=VERSION or w.shape!=LIMIT.shape or not (abs(w)<=LIMIT).all():
        raise ValueError('Unexpected steady policy')
    w.flags.writeable=False
    return w,policy['rules']


def choose(rules,features):
    return any(all((features[i]<=cut)==lower for i,cut,lower in rule) for rule in rules)


class Steady(Coordinated):
    """Handover control for a low-speed approach, disabled through any ramp."""
    def __init__(self,*args,steady_weights=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.steady_w,self.steady_rules=load_steady() if steady_weights is None else (steady_weights,None)

    def reset(self):
        super().reset()
        self.steady_enabled=None
        self.steady_context=None
        self.steady_count=0
        self.steady_balance=0.
        self.steady_prev=np.zeros(6)

    def step(self,body,speed,edges,delta,axle,force):
        out=super().step(body,speed,edges,delta,axle,force)
        cmd=float(body[0])
        if cmd<=0.:return out
        if cmd>=.60 or self.braking>0.:
            self.steady_enabled=False
        if self.steady_enabled is False:return out
        p,q=self.support
        f,r=sum(force[:2]),sum(force[2:])
        estimate=(p-q)/(p+q+self.uncertainty+80.)
        self.steady_balance=.65*self.steady_balance+.35*(.5*estimate+.5*(f-r)/(f+r+80.))
        tall=[x for x,h in edges if -.38<x<.24 and .073<h<.125]
        if not tall:return out
        if self.steady_enabled is None:
            self.steady_context=[float(z) for z in context([*self.last,p,q,self.uncertainty])]
            self.steady_enabled=self.steady_rules is None or choose(self.steady_rules,self.steady_context)
            if not self.steady_enabled:return out
        self.steady_count+=1
        b=self.steady_balance
        error=np.tanh(5.*(cmd-speed)-3.*self.last[2])
        w=self.steady_w
        lift=clip(max(1.-abs(x-.125-w[10])/.115 for x in tall))
        release=clip(max(1.-abs(x+.082-w[11])/.125 for x in tall))
        u,v=lift*(1.-.42*b),release*(1.+.42*b)
        corr=np.array([w[0]*u,w[1]*u,w[2]*v+w[6]*error*(1.+b)+w[8]*b,
                       w[3]*v,w[4]*v,w[5]*u+w[7]*error*(1.-b)-w[9]*b])
        self.steady_prev=.54*self.steady_prev+.46*corr
        return np.clip(out+clip((.60-cmd)/.05)*self.steady_prev,-CAP,CAP)
