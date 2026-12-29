"""Deployment boundary: the low-level command takes only encoder samples."""
import numpy as np
from .step_env import SCALE, Q0, P, D


def queue(io,scale,delta,legs,steer):
    target=np.zeros((4,4))
    target[:,:3]=legs/SCALE[:3]
    target[:,3]=(np.repeat(delta[2::3],2)+np.array([-steer,steer,-steer,steer]))/scale[3]
    action=io.issue(target.ravel())*scale
    dq=np.zeros(16)
    dq[3::4]=action[3::4]
    action[3::4]=0.
    return action,Q0+action,dq


def servo(target,speed,feedback,limits):
    q,rate=feedback
    return np.clip(P*(target-q)+D*(speed-rate),-limits,limits)
