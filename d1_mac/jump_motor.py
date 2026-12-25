"""MuJoCo jump action table, exported by jump_train at 50 Hz."""
from functools import lru_cache
from pathlib import Path
import json
import math

FILE = Path(__file__).parent/'results/nav_jump_rl/motor.json'


@lru_cache(maxsize=1)
def motor_weights():
    w = json.loads(FILE.read_text())
    ends = w['ends']
    if (w['version']!='D1-jump-1' or len(w['frames'])!=50 or
        len(ends)!=4 or ends[-1]!=50 or not all(type(n) is int for n in ends) or
        not 0<ends[0]<ends[1]<ends[2]<ends[3] or
        not all(math.isfinite(w[k]) for k in ('runupMps','triggerM','triggerSlope')) or
        any(len(row)!=5 or not all(math.isfinite(v) and abs(v)<=limit
            for v,limit in zip(row,(.25,.4,.25,.4,1.))) for row in w['frames'])):
        raise ValueError('Invalid D1 jump policy')
    return w


@lru_cache(maxsize=1)
def power_weights():
    w = _power_table('motor.json')
    return dict(w,loaded=_power_table('loaded.json')['frames'])


def _power_table(name):
    w = json.loads((FILE.parents[1]/'jump_power'/name).read_text())
    if (w['version']!='D1-power-1' or len(w['frames'])!=50 or
            w['ends']!=[14,20,31,50] or
            any(w[k]!=motor_weights()[k] for k in ('runupMps','triggerM','triggerSlope')) or
            any(len(row)!=9 or not all(math.isfinite(v) and abs(v)<=limit
                for v,limit in zip(row,(1.,)+(.25,.4)*4)) for row in w['frames'])):
        raise ValueError('Invalid D1 power policy')
    return w


def knee_load(qpos):
    """Preload signal from the four knee encoders, once before crouching."""
    angle = sum(qpos[9:23:4])*.25
    return min(1.,max(0.,(-1.5385-angle)/.004))


def trigger_distance(speed,w=None):
    """First crossing of this centre-to-centre range starts the 20 ms sequence."""
    w = motor_weights() if w is None else w
    return w['triggerM']+w['triggerSlope']*(speed-w['runupMps'])


def jump_action(frame,w=None,load=0.):
    """Return normalized wheel request and 4 x 3 joint offsets, in radians."""
    w = motor_weights() if w is None else w
    if not 0<=frame<len(w['frames']):
        raise ValueError('Invalid jump frame')
    if w['version']=='D1-power-1':
        row = w['frames'][frame]
        if load:
            row = [a+load*(b-a) for a,b in zip(row,w['loaded'][frame])]
        return row[0],tuple((0.,row[j],row[j+1]) for j in (1,3,5,7))
    ft,fc,rt,rc,base = w['frames'][frame]
    front,rear = (0.,ft,fc),(0.,rt,rc)
    return base,(front,front,rear,rear)
