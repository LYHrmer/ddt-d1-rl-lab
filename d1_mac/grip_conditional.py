"""Conditional drive-action advantages. No scenario metadata in the controller."""
from functools import lru_cache
from hashlib import sha256
import json
import math
import numpy as np

from .conditional_actions import Allocation, ROOT, GAINS
from .grip_split_value import FEATURES, PERIOD, balanced_model, balanced_signatures, predict

VERSION = 'conditional-drive-v1'
PARAMS = ('pose_threshold','drive_margin','bias_cost','pose_mix','progress','pitch','handoff')
LOW = np.array([-.1, -.08, -.14, 0., -.18, -.16, -.18])
HIGH = np.array([.62, .45, .18, 1., .18, .16, .18])
DEFAULT = np.array([.30, .09, .02, .5, .04, .03, 0.])
DEFAULT.flags.writeable = False


def signatures():
    return dict(balanced_signatures(), conditional=sha256((ROOT/'policy.json').read_bytes()).hexdigest())


def validate(d):
    def valid(t, depth=0):
        if not isinstance(t,list):
            return False
        if len(t)==9:
            return all(isinstance(v,(int,float)) and -1.<=v<=1. for v in t)
        if len(t)!=4 or depth>=10:
            return False
        i,cut,a,b = t
        return (type(i) is int and 0<=i<len(FEATURES) and math.isfinite(cut)
                and valid(a,depth+1) and valid(b,depth+1))
    w = np.asarray(d['weights'])
    if (d['version']!=VERSION or d['features']!=list(FEATURES) or d['period']!=PERIOD
            or d['actions']!=list(map(list,GAINS)) or d['params']!=list(PARAMS)
            or w.shape!=LOW.shape or not ((w>=LOW)&(w<=HIGH)).all()
            or d['base']!=balanced_signatures() or not d['forest']
            or not all(valid(t) for t in d['forest'])):
        raise ValueError('Incompatible conditional drive policy')
    return d


@lru_cache(None)
def model():
    return validate(json.loads((ROOT/'policy.json').read_text()))


def values(forest, obs):
    # Joint splits, distinct leaf estimates Q(s,pose,drive) for all eight actions.
    leaves = []
    for node in forest:
        while len(node)==4:
            i,cut,left,right = node
            node = left if obs[i]<=cut else right
        leaves.append(node)
    z = np.mean(leaves,axis=0)
    return float(z[0]), z[1:].reshape(2,4)


def rank_drive(q, pose, obs, w, disable=None):
    # Threshold and allocation costs are calibrated by full-episode return.
    # Only the ablation collapses the drive estimates over both leg actions.
    row = q[pose] if disable!='marginal' else q.mean(axis=0)
    value = row.copy()
    value[0] += w[1] - w[4]*math.tanh(27.*obs[0]) + w[5]*math.tanh(4.*abs(obs[27]))
    bias = w[6]*math.tanh(3.*obs[28])
    value[2] += bias-w[2]
    value[3] -= bias+w[2]
    mode = int(np.argmax(value[:2] if disable=='symmetric' else value))
    return mode,float(row[mode]-row[0])


def policy(obs, w, forest, disable=None):
    prev = predict(balanced_model()['heads']['pose'],obs)
    pose_gain, q = values(forest,obs)
    score = (1.-w[3])*prev + w[3]*pose_gain
    pose = int(score>w[0])
    mode, gain = rank_drive(q,pose,obs,w,disable)
    return pose,mode,(score,gain),q


class Conditional(Allocation):
    def __init__(self, params=None, forest=None, disable=None):
        self.params = model()['weights'] if params is None else params
        self.forest = model()['forest'] if forest is None else forest
        if disable not in (None,'marginal','symmetric'):
            raise ValueError('Unknown conditional ablation')
        self.disabled_choice = disable
        super().__init__()

    def reset(self):
        super().reset()
        self.counts = [[0]*4 for _ in range(2)]

    def select(self,obs):
        pose, mode, self.advantages, _ = policy(obs,self.params,self.forest,self.disabled_choice)
        self.counts[pose][mode] += 1
        return pose, mode
