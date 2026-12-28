"""Continuous wheel action optimization using paired rollouts and predictive uncertainty."""
from functools import lru_cache
from hashlib import sha256
import json
import numpy as np
from .grip_chain import Chain, ACTIONS, OBS, ROOT as PRIOR, signatures as prior_signatures

ROOT=PRIOR.parent/'stair_delta'
VERSION='delta-1'
FEATURES=OBS+('chain_front','chain_rear','chain_split','chain_q','chain_impulse')
PARAMS=('disagreement','uncertainty','effort','margin','front_gain','amplitude')
INITIAL=(.65,.06,.025,.05,.03,.8)
NEUTRAL=ACTIONS[0]
BASIS=12
MEMBERS=5
# The optimizer works in normalized coordinates. The sentinel -1 in a
# physical command keeps the per-wheel PD law, including for nonzero rates.
RANGE=1.3


def signatures():
    return dict(prior_signatures(),delta=sha256((ROOT/'policy.json').read_bytes()).hexdigest())


def basis(commands):
    a=np.asarray(commands,dtype=float)
    f,r,s=np.moveaxis(a,-1,0)
    f,r=f/RANGE,r/RANGE
    on=(s>=0.).astype(float)
    t=on*(s-.5)/.28
    return np.stack([np.ones_like(f),f,r,t,on,f*f,r*r,t*t,f*r,f*t,r*t,(f+r)*on],axis=-1)


def validate(d):
    if (d['version']!=VERSION or d['base']!=prior_signatures() or
            d['features']!=list(FEATURES) or d['params']!=list(PARAMS)
            or d['period']!=10 or len(d['networks'])!=MEMBERS):
        raise ValueError('Incompatible Delta metadata')
    def check(x,shape):
        z=np.asarray(x,float)
        if z.shape!=shape or not np.isfinite(z).all():
            raise ValueError('Invalid Delta tensor')
        return z
    n=len(FEATURES)
    check(d['center'],(n,))
    if (check(d['scale'],(n,))<=0.).any() or not .1<=d['calibration']<=5.:
        raise ValueError('Invalid normalization')
    w=check(d['actor'],(len(PARAMS),))
    if np.any(w<0.) or w[-1]>1. or not w[-1]>0.:
        raise ValueError('Invalid action bounds')
    for net in d['networks']:
        for (a,b),s,t in zip(net,(n,48,32),(48,32,BASIS*3),strict=True):
            check(a,(t,s))
            check(b,(t,))
    return d


def compile_model(d):
    nets=[(np.array(a),np.array(b)) for layer in zip(*d['networks'],strict=True)
          for a,b in [zip(*layer,strict=True)]]
    return dict(d,center=np.array(d['center']),scale=np.array(d['scale']),networks=nets)


@lru_cache(None)
def model():
    return compile_model(validate(json.loads((ROOT/'policy.json').read_text())))


def heads(m,x):
    h=np.clip((np.asarray(x)-m['center'])/m['scale'],-4.,4.)
    for i,(a,b) in enumerate(m['networks']):
        h=np.einsum('kij,j->ki' if i==0 else 'kij,kj->ki',a,h)+b
        if i<2:
            h=np.tanh(h)
    if not np.isfinite(h).all():
        raise ValueError('Nonfinite Delta critic')
    return h.reshape(MEMBERS,3,BASIS)


def predict(h,actions,calibration):
    # Suppress the constant term of the paired return at every state.
    phi=basis(actions)
    out=np.einsum('kij,aj->ika',h,phi)
    gain,raw,s=out
    gain=gain-h[:,0,:1]
    mu=np.logaddexp(0.,raw)*3.
    sigma=(np.logaddexp(0.,s)+.04)*3.
    std=calibration*np.sqrt((sigma*sigma).mean(0)+mu.var(0))
    return gain.mean(0),gain.std(0),mu.mean(0),std


def seeds():
    axes=np.eye(3)*.68
    z=np.vstack([np.zeros(3),axes,-axes,[[i*.6,j*.6,k*.6] for i in (-1,1)
                                       for j in (-1,1) for k in (-1,1)]])
    return np.vstack([np.c_[z,np.ones(len(z))],np.c_[z[:5],np.zeros(5)]])


STARTS=seeds()
STENCIL=np.vstack([np.zeros(3),np.eye(3),-np.eye(3)])


def physical(z,limit):
    return np.stack([z[:,0]*RANGE*limit,z[:,1]*RANGE*limit,
                     np.where(z[:,3]>0.,(.5+z[:,2]*.28*limit).clip(.22,.78),-1.)],axis=1)


def optimize(m,x,disable=None):
    h=heads(m,x)
    risk,noise,effort,margin,front,limit=m['actor']
    if disable=='uncertainty':
        risk=noise=0.
    def evaluate(commands):
        gain,spread,mu,std=predict(h,commands,m['calibration'])
        effort2=(commands[:,0]**2+commands[:,1]**2)+.20*(commands[:,2]>=0.)
        # Assess only the improvement over the matched neutral, with a
        # cost for forecast uncertainty proportional to intervention size.
        score=(gain-risk*spread+front*(mu-mu[0])-effort*effort2
               -noise*std*np.sqrt(effort2))
        return score,gain,mu,std
    if disable=='discrete':
        candidates=np.array(ACTIONS)
        score,gain,mu,std=evaluate(candidates)
    else:
        coords=STARTS.copy()
        # Three rounds of continuous elite updates plus shrinking local
        # perturbations. Optimize split-enabled and ordinary PD separately.
        for scale in (.40,.18,.065,0.):
            candidates=np.vstack([NEUTRAL,physical(coords,limit)])
            score,gain,mu,std=evaluate(candidates)
            if not scale:
                break
            next_coords=[]
            for enabled in (0,1):
                ids=np.flatnonzero(coords[:,3]==enabled)
                top=ids[np.argsort(score[1:][ids])[-4:]]
                a=score[1:][top]
                w=np.exp((a-a.max())/.045)
                mean=w@coords[top,:3]/w.sum()
                best=coords[top[-1],:3]
                center=.55*best+.45*mean
                z=np.vstack([best,mean,center+scale*STENCIL]).clip(-1.,1.)
                next_coords.append(np.c_[z,np.full(len(z),enabled)])
            coords=np.vstack(next_coords)
    k=int(score.argmax())
    if score[k]<=margin or disable=='neutral':
        k=0
    return tuple(map(float,candidates[k])),float(gain[k]),float(mu[k]),float(std[k])


class Delta(Chain):
    def __init__(self,delta_model=None,disable=None):
        if disable not in (None,'uncertainty','discrete','neutral'):
            raise ValueError('Unknown intervention')
        self.delta_net=model() if delta_model is None else delta_model
        self.delta_disabled=disable
        super().__init__()

    def clear_command(self):
        super().clear_command()
        self.delta_action=NEUTRAL
        self.traction_std=0.

    def choose_motor(self,state):
        k,q,j=super().choose_motor(state)
        x=(*state,*ACTIONS[k],q,j)
        self.delta_action,value,mu,self.traction_std=optimize(self.delta_net,x,self.delta_disabled)
        return k,value,mu

    def motor_command(self):
        return self.delta_action
