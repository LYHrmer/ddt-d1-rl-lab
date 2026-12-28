"""Adaptive fusion of three Horizon heads and measured traction preferences."""
from functools import lru_cache
from hashlib import sha256
import json
import math

import numpy as np

from .grip_horizon import (Horizon, WINDOWS, estimate, features, INPUTS, PERIOD, GAINS,
                           signatures as prior_signatures, model as prior, valid_tree, ROOT as PRIOR)

ROOT = PRIOR.parent / 'stair_blend'
VERSION = 'blend-1'
GATE = ('intercept','contact_sum','contact_difference','risk','slip_difference',
        'load_shift','predicted_tilt','disagreement')
# Complete traversal is the reference logit. All gate coefficients and the
# remaining action preferences are optimised jointly on physical rollouts.
PARAMS = tuple(f'{h}_{k}' for h in WINDOWS[:2] for k in GATE) + (
    'traction_short','traction_complete','pose_prior','drive_prior','soften_cost',
    'change_cost','bias_cost','transfer','recent_cost','drive_bias')
LOW = np.array([-3.]*(2*len(GATE))+[.07,.07,.08,.08,-.1,-.22,-.18,-.22,0.,-.24])
HIGH = np.array([3.]*(2*len(GATE))+[1.15,1.25,1.15,1.3,.62,.24,.18,.25,.28,.24])
START = np.array([-.55,0.,0.,0.,0.,0.,0.,0.,.0,0.,0.,0.,0.,0.,0.,0.,
                  .34,.58,.65,.65,.29,.02,.015,.055,.06,0.])
FORCE = ('immediate','terminal')


def signatures():
    return dict(prior_signatures(),blend=sha256((ROOT/'policy.json').read_bytes()).hexdigest())


def validate(d):
    w=np.asarray(d['params'],float)
    avg=np.asarray(d['average'],float)
    if (d['version']!=VERSION or d['inputs']!=list(INPUTS) or d['base']!=prior_signatures()
            or d['period']!=PERIOD or d['names']!=list(PARAMS) or d['gate']!=list(GATE)
            or d['actions']!=list(map(list,GAINS)) or w.shape!=LOW.shape
            or not ((LOW<=w)&(w<=HIGH)).all() or avg.shape!=(3,) or not (avg>0).all()
            or abs(float(avg.sum())-1.)>1.e-8 or set(d['heads'])!=set(FORCE)
            or not all(head and all(valid_tree(t) for t in head) for head in d['heads'].values())):
        raise ValueError('Invalid Blend policy or incompatible dependencies')
    return d


@lru_cache(None)
def model():
    return validate(json.loads((ROOT/'policy.json').read_text()))


def context(x,scores):
    # Only proprioception, current contact history and predictive disagreement.
    return np.array([1.,x[15]+x[16]-1.,x[15]-x[16],2.*x[9]-1.,x[17]-x[18],
                      math.tanh(3.*x[4]),math.tanh(4.*abs(x[27])),
                      np.max(np.ptp(scores,axis=0))])


def gate(x,scores,w):
    logits=np.zeros(3)
    logits[:2]=np.asarray(w[:2*len(GATE)]).reshape(2,-1)@context(x,scores)
    a=np.exp(logits-logits.max())
    return a/a.sum()


def decide(x,scores,force,w,recent,average,disable=None):
    weights=np.asarray(average) if disable=='fixed' else gate(x,scores,w)
    short,full,posture,drive,pose_cost,cost,bias,transfer,repeat,direction=w[2*len(GATE):]
    q=weights@scores
    if disable!='traction':
        q+=short*force[0]+full*force[1]
    q=q.reshape(2,4)
    q+=drive*x[-8:].reshape(2,4)
    q[1]+=posture*.5*(x[-10]+x[-9])-pose_cost
    q[:,1:]-=cost
    q[:,2:]-=bias
    shift=direction+transfer*math.tanh(3.*x[28])-repeat*recent
    q[:,2]+=shift
    q[:,3]-=shift
    a=int(q.argmax())
    p,k=divmod(a,4)
    if disable=='hold':
        k,a=0,p*4
    advantages=(float(q[1].max()-q[0].max()),float(q[p,k]-q[p,0]))
    return p,k,advantages,tuple(map(float,weights)),tuple(map(float,scores[:,a])),tuple(map(float,force[:,a]))


class Blend(Horizon):
    def __init__(self,policy=None,disable=None):
        if disable not in (None,'fixed','traction','hold'):
            raise ValueError('Unknown Blend ablation')
        self.blend_policy=model() if policy is None else policy
        self.blend_ablation=disable
        super().__init__()

    def clear_estimates(self):
        self.blend_weights=(0.,0.,0.)
        self.traction_values=(0.,0.)

    def clear_settle(self):
        super().clear_settle()
        self.clear_estimates()

    def shape_response(self,on,*args):
        super().shape_response(on,*args)
        if not on or self.settle_age==1:
            self.clear_estimates()

    def select(self,obs):
        x=features(obs)
        scores=np.stack([estimate(self.heads[h],x) for h in WINDOWS])
        d=self.blend_policy
        values=np.stack([estimate(d['heads'][k],x) for k in FORCE])
        (pose,k,self.advantages,self.blend_weights,self.horizons,self.traction_values)=decide(
            x,scores,values,d['params'],self.recent_bias,d['average'],self.blend_ablation)
        self.recent_bias=.6*self.recent_bias+.4*((k==2)-(k==3))
        self.counts[pose][k]+=1
        return pose,k
