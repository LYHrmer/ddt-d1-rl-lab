"""Use causal recovery history to reevaluate leg authority, wheel effort and exit."""
from functools import lru_cache
from hashlib import sha256
import json
import math
import numpy as np
from .grip_feedback import room
from .grip_settle import signatures as prior_signatures
from .effect_cases import ROOT
from .effect_probe import History,OBS

VERSION='effect-v1'
ENTRY=('entry_base','entry_gap','entry_pitch')
SPAN=np.array([.2,.22,.2])
FIELDS=('authority','hold_value','lag','righting','churn','pitch','drive_gain',
        'drive_lag','drive_rate','handoff','front_flex','rear_flex','front_damping',
        'rear_damping','continue','exit_value','exit_lag','exit_righting','fade','exit_bias')
LOW=np.array([-.2,.05,-1.,-.8,-.8,-.9,-.3,-1.,-.85,-.9,-.08,-.08,-.08,-.08,-.18,.03,-.24,-.24,0.,-.09])
HIGH=np.array([1.5,1.5,1.,.8,.8,.9,2.2,1.4,.85,.9,.08,.08,.08,.08,.18,.56,.24,.24,1.,.09])


def signatures():
    old=prior_signatures()
    old['settle']=old.pop('policy.json')
    return dict(old,**{'policy.json':sha256((ROOT/'policy.json').read_bytes()).hexdigest()})


def prepare(probe):
    center,scale,coefs=[np.asarray(probe[k],float) for k in ('center','scale','coef')]
    if (list(OBS)!=probe['features'] or center.shape!=(len(OBS),) or scale.shape!=center.shape
            or coefs.shape!=(2,len(OBS)+1) or not np.all(scale>0)
            or any(not np.isfinite(z).all() for z in (center,scale,coefs))):
        raise ValueError('Bad recovery observations or value model')
    for x in center,scale,coefs:x.flags.writeable=False
    return center,scale,coefs


@lru_cache(None)
def model():
    d=json.loads((ROOT/'policy.json').read_text())
    w=np.asarray(d['action'],float)
    fields=FIELDS+ENTRY if len(w)==len(FIELDS)+len(ENTRY) else FIELDS
    if (d['version']!=VERSION or d['features']!=list(fields) or w.shape!=(len(fields),)
            or not ((w[:len(LOW)]>=LOW)&(w[:len(LOW)]<=HIGH)).all()
            or (fields!=FIELDS and not (abs(w[len(LOW):])<=SPAN).all())):
        raise ValueError('Bad Effect policy')
    w.flags.writeable=False
    return w,prepare(d['probe'])


@lru_cache(None)
def fit_model():
    return prepare(json.loads((ROOT/'probes.json').read_text())['model'])


def predict(obs,fit):
    center,scale,w=fit
    z=np.clip((np.asarray(obs)-center)/scale,-3.,3.)
    return np.tanh(2.5*(w[:,0]+w[:,1:]@z))


class Effect(History):
    def __init__(self,effect_weights=None,disable=None):
        self.ew=effect_weights
        self.omit_effect=disable
        super().__init__()

    def duration_score(self,score,x,angle,gyro,error):
        prior=super().duration_score(score,x,angle,gyro,error)
        w,fit=model() if self.ew is None else (self.ew,fit_model())
        o=self.effect_obs
        if self.omit_effect=='history':
            o=(0.,0.,0.,gyro,0.,0.,self.settle_ready,x[15],*o[8:])
        weaker,release=predict(o,fit) if self.omit_effect!='value' else (0.,0.)
        self.effect_value=float(min(weaker,release))
        self.lag_signal=math.tanh(27.*o[0])
        self.trend=math.tanh(5.*o[1])
        righting=math.tanh(6.*o[2])
        self.effect_gain=float(np.clip(w[0]+w[1]*weaker+w[2]*self.lag_signal+
            w[3]*righting+w[4]*math.tanh(o[5])+w[5]*math.tanh(4.*o[11]),0.,1.5))
        if self.omit_effect=='timing':return prior
        if self.in_recovery:
            return (prior+w[14]+w[15]*release+w[16]*self.lag_signal+
                    w[17]*righting+w[19]*o[12])
        if len(w)>len(FIELDS):
            return prior+w[20]+w[21]*self.lag_signal+w[22]*math.tanh(3.*angle)
        return prior

    def shape_response(self,on,u,x,angle,gyro,error):
        # Modulate only the Settle residual. Keep the base Feedback controller.
        base=self.phase_filter.copy()
        super().shape_response(on,u,x,angle,gyro,error)
        if not on:
            self.effect_gain=0.
            return
        w=model()[0] if self.ew is None else self.ew
        gain=self.effect_gain
        if self.omit_effect=='posture':gain=self.effect_gain=1.
        f,r=self.contact_phase
        damping=math.tanh(-.6*gyro)
        lean=math.tanh(-3.*angle)
        drive=w[6]*math.tanh(4.*self.phase_state[0])+w[7]*self.lag_signal+w[8]*self.trend
        shift=w[9]*self.distribution
        for i,(j,c,cmd) in enumerate(((0,f,drive+shift),(3,r,drive-shift))):
            if self.omit_effect!='posture':
                s=slice(j,j+2)
                self.phase_filter[s]=base[s]+gain*(self.phase_filter[s]-base[s])
                self.phase_filter[j+1]+=c*self.coord_gain*(w[10+i]*lean+w[12+i]*damping)
            if self.omit_effect!='drive':
                q=j+2
                self.phase_filter[q]=base[q]+w[18]*(self.phase_filter[q]-base[q])
                space=room(u+self.phase_filter,self.contact_phase,self.slip_pair,1 if cmd>=0 else -1)[i]
                self.phase_filter[q]+=space*self.coord_gain*cmd
