"""Multiscale action preferences for the D1 recovery controller."""
from functools import lru_cache
from hashlib import sha256
import json
import math
import numpy as np

from .conditional_actions import Allocation, ARMS, GAINS, ROOT as PREVIOUS
from .grip_conditional import model as prior, signatures as prior_signatures, values as old_values
from .grip_split_value import FEATURES, PERIOD, balanced_model, predict

ROOT = PREVIOUS.parent/'stair_horizon'
VERSION = 'horizon-v1'
WINDOWS = ('400ms','1200ms','finish')
PARAMS = ('quick','middle','complete','posture','drive','pose_cost','change_cost',
          'bias_cost','repeat_cost','transfer')
LOW = np.array([.12,.12,.12,.08,.08,-.04,-.16,-.08,0.,-.14])
HIGH = np.array([1.,1.,1.,.7,1.,.42,.22,.16,.42,.14])
START = np.array([.26,.35,.39,.36,.5,.16,.01,.02,.15,0.])
START.flags.writeable = False
INPUTS = FEATURES + ('prior_pose','prior_short') + tuple('prior_%d_%d'%a for a in ARMS)


def signatures():
    return dict(prior_signatures(), horizon=sha256((ROOT/'policy.json').read_bytes()).hexdigest())


def valid_tree(t,level=0):
    if not isinstance(t,list):
        return False
    if len(t)==8:
        return all(type(v) in (float,int) and -1.<=v<=1. for v in t)
    if level>=9 or len(t)!=4:
        return False
    i,c,l,r = t
    return (type(i) is int and 0<=i<len(INPUTS) and type(c) in (float,int) and math.isfinite(c)
            and valid_tree(l,level+1) and valid_tree(r,level+1))


def validate(d):
    w = np.asarray(d['params'])
    if (d['version']!=VERSION or d['inputs']!=list(INPUTS) or d['period']!=PERIOD
            or d['names']!=list(PARAMS) or d['actions']!=list(map(list,GAINS))
            or d['base']!=prior_signatures() or set(d['heads'])!=set(WINDOWS)
            or w.shape!=LOW.shape or not ((LOW<=w)&(w<=HIGH)).all()
            or not all(head and all(valid_tree(t) for t in head) for head in d['heads'].values())):
        raise ValueError('Invalid horizon policy or incompatible parent')
    return d


@lru_cache(None)
def model():
    return validate(json.loads((ROOT/'policy.json').read_text()))


@lru_cache(None)
def active_choice():
    """Secondary development objective. Never rank the test episodes."""
    d = json.loads((ROOT/'training.json').read_text())
    candidates = d['validation']
    if candidates[d['selected']]['params']!=model()['params']:
        raise ValueError('Stale validation table')
    def key(j):
        r = candidates[j]
        s = r['summary']
        return (all(t['passed'] for t in r['focus']),s['rear']<.60,
                s['active4'],s['passed'],s['mean'])
    i = max(range(len(candidates)),key=key)
    params = candidates[i]['params']
    validate(dict(model(),params=params))
    return i,tuple(params)


def features(obs):
    # Frozen scores from the previous driver, computed on the same causal input.
    old = predict(balanced_model()['heads']['pose'],obs)
    pose,q = old_values(prior()['forest'],obs)
    return np.array([*obs,old,pose,*q.ravel()])


def estimate(head, x):
    leaves = []
    for node in head:
        while len(node)==4:
            j,c,l,r = node
            node = l if x[j]<=c else r
        leaves.append(node)
    return np.mean(leaves,axis=0)


def choose(x, scores, w, recent, only=None):
    # Q has a separate value for every leg/axle combination at each horizon.
    if only in ('short','medium','complete'):
        q = scores[('short','medium','complete').index(only)].copy()
    else:
        q = np.average(scores,axis=0,weights=w[:3])
    q = q.reshape(2,4)
    q += w[4]*x[-8:].reshape(2,4)
    q[1] += w[3]*(x[-10]+x[-9])*.5 - w[5]
    q[:,1:] -= w[6]
    q[:,2:] -= w[7]
    # A soft cost for repeatedly favouring either axle during this recovery.
    # It does not cap the number of times an axle can be selected.
    memory = 0. if only=='no_balance' else w[8]*recent
    shift = w[9]*math.tanh(3.*x[28])-memory
    q[:,2] += shift
    q[:,3] -= shift
    j = int(q.argmax())
    pose,k = ARMS[j]
    adv = (float(q[1].max()-q[0].max()),float(q[pose,k]-q[pose,0]))
    return pose,k,adv,tuple(map(float,scores[:,j]))


class Horizon(Allocation):
    def __init__(self,heads=None,params=None,only=None):
        if only not in (None,'short','medium','complete','no_balance'):
            raise ValueError('Unknown horizon ablation')
        self.heads = model()['heads'] if heads is None else heads
        self.params = model()['params'] if params is None else params
        self.only = only
        super().__init__()

    def reset(self):
        super().reset()
        self.counts = [[0]*4 for _ in range(2)]

    def clear_settle(self):
        super().clear_settle()
        self.recent_bias = 0.
        self.horizons = (0.,0.,0.)

    def shape_response(self,on,*args):
        super().shape_response(on,*args)
        if not on or self.settle_age==1:
            self.recent_bias = 0.
            self.horizons = (0.,0.,0.)

    def select(self,obs):
        x = features(obs)
        scores = np.stack([estimate(self.heads[h],x) for h in WINDOWS])
        p,k,self.advantages,self.horizons = choose(x,scores,self.params,self.recent_bias,self.only)
        self.recent_bias = .6*self.recent_bias+.4*((k==2)-(k==3))
        self.counts[p][k] += 1
        return p,k
