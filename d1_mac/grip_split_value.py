"""Independent advantages for two recovery channels on the frozen Settle controller."""
from functools import lru_cache
from hashlib import sha256
import json
import math
import numpy as np

from .effect_probe import History,OBS
from .grip_feedback import room
from .grip_settle import signatures as inherited,ROOT as PRIOR
from .grip_reserve import CAP

ROOT=PRIOR.parent/'stair_split_value'
VERSION='split-value-v1'
PERIOD=10
POSE=[0,1,3,4]
DRIVE=[2,5]
HEADS=('pose','drive')
FEATURES=OBS+('front_contact','rear_contact','front_slip','rear_slip',
              'wheel_front','wheel_rear','hip_delta_front','knee_delta_front',
              'hip_delta_rear','knee_delta_rear','wheel_delta_front','wheel_delta_rear',
              'pitch_forecast','load_bias','authority_front','authority_rear','command')


def signatures():
    d=inherited()
    d['settle']=d.pop('policy.json')
    d['policy.json']=sha256((ROOT/'policy.json').read_bytes()).hexdigest()
    return d


def balanced_signatures():
    d=inherited()
    d['settle']=d.pop('policy.json')
    d['balanced.json']=sha256((ROOT/'balanced.json').read_bytes()).hexdigest()
    return d


class Channels(History):
    """A common action definition used both to collect labels and to act."""
    def clear_settle(self):
        super().clear_settle()
        self.advantages=(0.,0.)
        self.mix=(0.,0.)
        self.decision=None

    def choose_channels(self,obs):
        return (0.,0.)

    def shape_response(self,on,u,x,angle,gyro,error):
        # Feedback and the existing termination rule stay common to all arms.
        base=self.phase_filter.copy()
        super().shape_response(on,u,x,angle,gyro,error)
        self.decision=None
        if not on or self.settle_age==1:
            self.advantages=self.mix=(0.,0.)
            return
        full=self.phase_filter
        # Option 1 for posture omits only the extra Settle hip/knee residual.
        # Option 1 for propulsion tracks recent progress using signed headroom.
        alt=base.copy()
        request=.45*math.tanh(4.*self.phase_state[0])+.22*math.tanh(27.*self.effect_lag)
        space=room(u+base,self.contact_phase,self.slip_pair,1 if request>0 else -1)
        for i,j in enumerate(DRIVE):
            alt[j]+=self.coord_gain*request*space[i]
        if (self.settle_age-2)%PERIOD==0:
            nominal=np.clip(u+full,-CAP,CAP)
            delta=np.clip(u+alt,-CAP,CAP)-nominal
            for i,c in enumerate(self.contact_phase):
                if not c:delta[i*3:i*3+3]=0.
            self.decision=tuple(map(float,(*self.effect_obs,*self.contact_phase,*self.slip_pair,
               *nominal[DRIVE],*delta[POSE],*delta[DRIVE],angle+.105*gyro,self.distribution,*space,x[0])))
            self.mix=self.choose_channels(self.decision)
        for amount,ids in zip(self.mix,(POSE,DRIVE)):
            if amount:
                full[ids]+=amount*(alt[ids]-full[ids])


class Intervention(Channels):
    """Only the next decision is perturbed. All later blocks revert to Settle."""
    branch=None
    first=None

    def choose_channels(self,obs):
        if self.branch is None:return (0.,0.)
        decision=self.branch
        self.first=obs
        self.branch=None
        return decision


def predict(head,obs):
    """Mean bounded return difference. Positive values favour the alternative."""
    total=0.
    for tree in head:
        node=tree
        while isinstance(node,list):
            j,cut,left,right=node
            node=left if obs[j]<=cut else right
        total+=node
    return total/len(head)


def validate(d):
    def check(node,level=0):
        if isinstance(node,list):
            if len(node)!=4 or level>=10:return False
            j,cut,l,r=node
            return (type(j) is int and 0<=j<len(FEATURES) and math.isfinite(cut)
                    and check(l,level+1) and check(r,level+1))
        return isinstance(node,(int,float)) and -1.<=node<=1.
    if (d['version']!=VERSION or d['features']!=list(FEATURES) or d['period']!=PERIOD
            or d['base']!=inherited() or set(d['heads'])!=set(HEADS)
            or any(not d['heads'][k] or not all(check(t) for t in d['heads'][k]) for k in HEADS)
            or any(not 0.<=d['threshold'][k]<=1. for k in HEADS)):
        raise ValueError('Invalid split-value model or Settle dependencies')
    return d


@lru_cache(None)
def model():
    return validate(json.loads((ROOT/'policy.json').read_text()))


class SplitValue(Channels):
    def __init__(self,value_policy=None):
        self.value_policy=value_policy
        super().__init__()

    def reset(self):
        super().reset()
        self.decisions=self.pose_changes=self.drive_changes=0

    def choose_channels(self,obs):
        p=model() if self.value_policy is None else self.value_policy
        self.advantages=tuple(predict(p['heads'][h],obs) for h in HEADS)
        mix=tuple(float(v>p['threshold'][h]) for h,v in zip(HEADS,self.advantages))
        self.decisions+=1
        self.pose_changes+=int(mix[0])
        self.drive_changes+=int(mix[1])
        return mix


@lru_cache(None)
def balanced_model():
    return validate(json.loads((ROOT/'balanced.json').read_text()))


class BalancedValue(SplitValue):
    def __init__(self):
        super().__init__(value_policy=balanced_model())
