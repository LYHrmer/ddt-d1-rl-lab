"""Decode learned retraction, landing, and feedback residuals once, before use."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np

from .jump_balance import balance_weights
from .jump_motor import power_weights

# Radians, fractions of full wheel command and feedback gains.
SCALE = np.array([.012,.024,.018,.035,.04,.047,.048,.04,.045,.028,.025,
                  .023,.022,.025,.023,.018,.015,.055,.055,.09,.014,.13,.014,
                  .020,.043,.043,.022,.018])*.64
CENTER = np.zeros(len(SCALE))
CENTER[1] = -.015
CENTER[[0,5,14,18,19,22,23,24,25]] = .007,-.012,.014,-.035,-.06,.01,-.019,.02,-.025


def policy(x):
    w = power_weights()
    (tf,kf,tr,kr,front_t,rear_t,front_k,rear_k,axle,thigh,back,
     flex,release,late,trim,fore,tail,coast,drive,kp,kd,land_p,land_d,
     last_push,extend,fold,diff,weight) = x
    delta = np.zeros((50,9))
    for i in range(4):
        a = 1+2*i
        b = a+1
        sign = 1 if i<2 else -1
        # Stagger retraction under the existing 2 ms actuator limits.
        for j,u in enumerate((.18,.55,.9),19):
            delta[j,a:b+1] = u*np.array((tf,kf) if i<2 else (tr,kr))
        if i<2:
            delta[19,b] += 2.4*extend
            delta[21,b] += 2.4*fold
        else:
            delta[18,a] = last_push
        delta[22:31,a:b+1] = (tf,kf) if i<2 else (tr,kr)
        delta[31:35,a] = front_t if i<2 else rear_t
        delta[31:35,b] = front_k if i<2 else rear_k
        delta[33:35,b] += sign*axle
        delta[35:41,a] = thigh if i<2 else back
        delta[35:38,b] = flex+sign*fore
        delta[38:41,b] = release+sign*trim
        delta[41:45,b] = late+sign*tail
        delta[45:48,b] = np.array([.75,.5,.25])*(late+sign*tail)
    delta[22:31,0] = coast
    delta[31:41,0] = drive
    limits = np.array([1.]+[.25,.4]*4)
    gains = np.array(balance_weights())
    gains[[0,1,6,7]] += kp,kd,land_p,land_d
    frames = {}
    for key in ('frames','loaded'):
        if key=='loaded':
            delta[18,[5,7]] += weight
            delta[31:35,[6,8]] += diff
        frames[key] = np.clip(np.array(w[key])+delta,-limits,limits).round(7).tolist()
    fixed = {key:w[key] for key in ('version','ends','triggerM','triggerSlope','runupMps')}
    return dict(fixed,**frames,gains=gains.round(8).tolist(),recovery=x.tolist())


def light_fraction(qpos):
    return min(1.,max(0.,(sum(qpos[9:23:4])*.25+1.5365)/.0035))


def _read(name):
    file = Path(__file__).parent/'results/jump_recovery'/name
    residual = np.asarray(json.loads(file.read_text())['residual'],float)
    if residual.shape!=SCALE.shape or not np.all(np.abs(residual)<=3*SCALE+1e-10):
        raise ValueError('Invalid D1 landing policy')
    return policy(residual)


@lru_cache(maxsize=1)
def recovery_weights():
    light = _read('light.json')
    return dict(_read('policy.json'),light=light['frames'],lightGains=light['gains'])


def conditioned(w,qpos):
    """Interpolate only once, at trigger time. Never modify the shared tables."""
    fraction = light_fraction(qpos) if 'light' in w else 0.
    if not fraction:
        return w
    def lerp(a,b):
        base = np.asarray(w[a])
        return (base+fraction*(np.asarray(w[b])-base)).tolist()
    return dict(w,frames=lerp('frames','light'),gains=lerp('gains','lightGains'))
