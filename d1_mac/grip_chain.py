"""Multi-decision axle controller. Deployment needs only NumPy and the frozen Blend parent."""
from functools import lru_cache
from hashlib import sha256
import json
import numpy as np

from .chain_drive import Drive, OBS, ACTIONS
from .grip_blend import signatures as prior_signatures, ROOT as PRIOR

ROOT=PRIOR.parent/'stair_chain'
VERSION='chain-1'
N=len(ACTIONS)
# Effective front traction, rate effort, contact-dependent axle drive preference.
PARAMS=('front_value','effort','front_bias','rear_bias','speed_debt','support',
        'front_slip','rear_slip','split','risk_brake','rate_gap','inertia')
LOW=np.array([.10,-.30,-.8,-.8,-.9,-.9,-.6,-.6,-.6,-.8,-.55,-.25])
HIGH=np.array([1.6,.55,.8,.8,.9,.9,.8,.8,.9,.8,.55,.35])
START=np.array([.47,.09,.12,-.03,.20,.15,.10,.10,.13,.07,-.08,.04])
GRID=np.array(ACTIONS)
F,R,S=GRID.T
SPLIT=np.where(S<0.,0.,(S-.5)*2.)


def signatures():
    return dict(prior_signatures(),chain=sha256((ROOT/'policy.json').read_bytes()).hexdigest())


def validate(d):
    if (d['version']!=VERSION or d['base']!=prior_signatures() or d['obs']!=list(OBS)
            or d['actions']!=GRID.tolist() or d['names']!=list(PARAMS)
            or d['nstep']!=3 or d['period']!=10):
        raise ValueError('Incompatible Chain metadata')
    def check(a,shape):
        z=np.asarray(a,float)
        if z.shape!=shape or not np.isfinite(z).all():
            raise ValueError('Invalid Chain tensor')
        return z
    w=check(d['params'],LOW.shape)
    check(d['center'],(len(OBS),))
    if ((w<LOW)|(w>HIGH)).any() or not (check(d['scale'],(len(OBS),))>0.).all():
        raise ValueError('Invalid Chain parameters')
    if len(d['nets'])!=3:
        raise ValueError('Expected three trained ensembles')
    for net in d['nets']:
        for (weight,bias),n,m in zip(net,(len(OBS),64,48),(64,48,3*N),strict=True):
            check(weight,(m,n))
            check(bias,(m,))
    return d


def compile_model(d):
    return dict(d,center=np.array(d['center']),scale=np.array(d['scale']),
                nets=[[(np.array(a),np.array(b)) for a,b in net] for net in d['nets']])


@lru_cache(None)
def model():
    return compile_model(validate(json.loads((ROOT/'policy.json').read_text())))


def predict(model,x):
    z=np.clip((np.asarray(x)-model['center'])/model['scale'],-5.,5.)
    scores=np.zeros(3*N)
    for (a,b),(c,d),(e,f) in model['nets']:
        h=np.tanh(np.einsum('ij,j->i',a,z)+b)
        h=np.tanh(np.einsum('ij,j->i',c,h)+d)
        scores+=np.einsum('ij,j->i',e,h)+f
    if not np.isfinite(scores).all():
        raise FloatingPointError('Non-finite Chain prediction')
    q,short,impulse=(scores/len(model['nets'])).reshape(3,N)
    return q,short,np.maximum(0.,impulse*5.)


def preference(q):
    # Preserve small advantages without magnifying almost tied predictions.
    return (q-q.mean())/(.25+q.std())


def select(x,forecast,w,disable=None):
    q,one,impulse=forecast
    a,effort,front,rear,debt,support,sf,sr,split,risk,gap,inertia=w
    score=preference(one if disable=='single' else q)
    if disable!='capacity':
        score+=a*preference(impulse)
    lead=np.tanh(3.8*x[10]+12.*x[0])
    diff=x[15]-x[16]
    score+=front*F+rear*R-effort*(F**2+R**2)
    score+=(debt*lead-risk*x[9])*(F+R)+support*diff*(F-R)
    score+=split*SPLIT+gap*np.abs(F-R)-sf*x[17]*F-sr*x[18]*R
    score-=inertia*(np.abs(F-x[-3])+np.abs(R-x[-2]))
    idx=int(score.argmax())
    return idx,float(q[idx]),float(impulse[idx])


class Chain(Drive):
    def __init__(self,params=None,disable=None):
        if disable not in (None,'single','capacity','torque','rate'):
            raise ValueError('Unknown Chain ablation')
        self.chain_net=model() if params is None else params
        if not isinstance(self.chain_net['center'],np.ndarray):
            self.chain_net=compile_model(self.chain_net)
        super().__init__(disable)

    def choose_motor(self,state):
        return select(state,predict(self.chain_net,state),self.chain_net['params'],self.disabled)
