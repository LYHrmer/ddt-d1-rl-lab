"""50 Hz landing feedback for the learned jump. All angles are in radians."""
import json
import math
from functools import lru_cache
from pathlib import Path

FILE = Path(__file__).parent/'results/nav_balance/balance.json'


@lru_cache(maxsize=1)
def balance_weights():
    gains = json.loads(FILE.read_text())['gains']
    if len(gains)!=30 or not all(math.isfinite(x) for x in gains):
        raise ValueError('Invalid D1 landing coefficients')
    return tuple(gains)


def _clip(v,limit):
    return min(limit,max(-limit,v))


def balance_action(frame,pitch,roll,gyro,wheel,legs,gains=None):
    """Correct axle and left/right loading once the high-level skill has tucked."""
    if frame is None or frame<31 or frame>=49:
        return wheel,legs
    if gains is None:
        gains = balance_weights()
    j = 0 if frame<35 else 6 if frame<40 else 12
    kp,kd,rp,rd,thigh,lateral = gains[j:j+6]
    decay = min(1.,(49-frame)/4.)
    step = (frame-31)//3
    front = _clip(kp*pitch+kd*gyro[1]+gains[24+step],.105)*decay
    right = _clip(rp*roll+rd*gyro[0],.105)*decay
    common = gains[18+step]*decay
    corrected = []
    for i,(hip,t,k) in enumerate(legs):
        x = front if i<2 else -front
        y = right if i%2 else -right
        corrected.append((hip,_clip(t+thigh*x+lateral*y,.25),_clip(k+common+x+y,.40)))
    return wheel,tuple(corrected)
