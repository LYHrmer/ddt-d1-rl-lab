"""Sensor-space features and fitted clearance value of the frozen Keel action."""
import math
import numpy as np
from .flux_policy import clip


def features(a,pos,v):
    # “seen” holds size estimates before compression, track is pose compensated.
    h,d=np.median(a.seen,axis=0)
    elapsed=.02*(a.tick-a.start) if a.start is not None else 0.
    distance=a.motion(0)-pos
    # Project to two different wheel crossing times from the current observation.
    speed=max(1.,a.goal)
    t=clip((distance-.60*speed+.016)/speed,.16) if a.start is None else -elapsed
    lead=a.motion(.48+t)-a.motion(0)
    tail=a.motion(.72+t)-a.motion(0)
    relative=(distance+t*(-v)-(.60*speed-.016))
    return [float(z) for z in [(h-.1)*30,(d-.115)*15,(speed-2.1)*4,
        (v-speed)*8,clip(a.velocity*2),a.acc*.6,lead*4,tail*4,
        (tail-lead)*12,clip(relative*7),elapsed*4,a.memory[2]*4,
        abs(a.velocity)*2,abs(a.acc)*.6,abs(tail)*4,(tail-lead)*12*(2.1-speed)*4,
        clip((tail+relative)*5),clip((lead+relative)*5),a.relief]]


def predict(model,x):
    # Random nonlinear features and two ridge-fitted return heads.
    b=np.asarray(x)
    z=np.r_[1.,b,np.tanh(np.einsum('ij,j->i',model['basis'],b)+model['bias'])]
    return np.clip(np.einsum('ij,j->i',model['weights'],z),0.,.14).tolist()


def unpack(model):
    return {k:np.asarray(model[k]) for k in ('basis','bias','weights')}
