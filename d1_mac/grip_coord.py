"""Native joint stair policy with a learned choice at the start of a speed decrease."""
from functools import lru_cache
import json

import numpy as np

from .grip_coord_action import LIMIT, ROOT, VERSION, coordinate
from .grip_joint import Joint

CONTEXT=('speed_error','pitch','pitch_rate','front_share','load_forecast','uncertainty',
         'edge_offset','slip','deceleration')


def context(agent,body,speed,edges,force,drop):
    f,r=sum(force[:2]),sum(force[2:])
    p,q=agent.support
    offset=min((x for x,h in edges if -.18<x<.50 and .073<h<=.125), default=.50)
    return [float(x) for x in (body[0]-speed,body[3],body[4],(f-r)/(f+r+60.),
            (p-q)/(p+q+agent.uncertainty+100.),agent.uncertainty,offset,agent.risk,drop/.02)]


@lru_cache(None)
def load():
    record=json.loads((ROOT/'policy.json').read_text())
    weights=np.asarray(record['weights'],float)
    if (record['version']!=VERSION or record['context']!=list(CONTEXT) or weights.ndim!=2
            or weights.shape[1:]!=LIMIT.shape or not (np.abs(weights)<=LIMIT).all()):
        raise ValueError('Unexpected coordinated stair policy')
    weights.flags.writeable=False
    return record['tree'],weights


def option(tree,x):
    while 'action' not in tree:
        tree=tree['left'] if x[tree['feature']]<=tree['split'] else tree['right']
    return tree['action']


class Coordinated(Joint):
    """Select once per braking event and continuously recompute the six controls."""
    def __init__(self, candidate=None, ablate=None):
        super().__init__()
        self.candidate=candidate
        self.ablate=ablate

    def reset(self):
        super().reset()
        self.entry=None
        self.choice=None
        self.coord_gain=0.
        self.coord_count=0
        self.coord_phase=(0.,0.)

    def step(self,body,speed,edges,delta,axle,force):
        last=self.last_request
        out=super().step(body,speed,edges,delta,axle,force)
        self.coord_gain=0.
        self.coord_phase=(0.,0.)
        if body[0]<=0. or self.braking<.01:
            self.entry=self.choice=None
            return out
        if self.entry is None:
            drop=0. if last is None else max(0.,last-body[0])
            self.entry=context(self,body,speed,edges,force,drop)
            if self.candidate is None:
                tree,weights=load()
                self.choice=option(tree,self.entry)
                self.active_weights=weights[self.choice]
            else:
                self.active_weights=self.candidate
        return coordinate(self,out,self.base_delta,body,speed,edges,force,self.active_weights,self.ablate)
