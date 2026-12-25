"""Fit the second endpoint of the jump action table under varied payload and grip."""
import argparse
import json
from functools import partial
from pathlib import Path
import numpy as np

from .jump_motor import jump_action
from .power_train import Trial, DISTRIBUTION, OUT, decode, train


def case(mass,mu,position,speed,damping,inertia):
    return (speed,position,.17,.11,.04),(mass,mu,damping,inertia)


TRAIN = (
    case(1.16,.38,2.50,1.28,1.18,1.19),case(1.15,.46,2.51,1.28,1.05,1.1),
    case(1.10,.58,2.43,1.27,1.13,1.13),case(1.19,.36,2.67,1.28,1.1,1.21),
    case(1.14,.85,2.50,1.29,.94,1.14),case(1.18,.42,2.49,1.28,1.17,1.18),
    case(1.09,.39,2.34,1.28,1.14,1.08),case(1.16,.38,2.46,1.28,1.18,1.19))
VALID = (
    case(1.15,.4,2.52,1.28,1.14,1.16),case(1.18,.38,2.53,1.28,1.18,1.2),
    case(1.17,.48,2.50,1.29,.90,1.17),case(1.16,.38,2.58,1.27,1.18,1.19),
    case(1.07,.75,2.54,1.28,1.12,1.05),case(1.12,.36,2.47,1.28,1.17,1.15))

_cache = {}


def evaluate(task,base):
    x,cases = task
    w = decode(x)
    full = np.asarray(w['frames'])
    scores = []
    for key in cases:
        if key not in _cache:
            setting,values = key
            _cache[key] = Trial(setting,dict(zip(('mass','mu','damping','inertia'),values)))
        t = _cache[key]
        w['frames'] = (base+t.load*(full-base)).tolist()
        scores.append(t.run([jump_action(i,w) for i in range(50)]))
    return float(.5*np.mean(scores)+.5*min(scores))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=80616)
    p.add_argument('--rounds',type=int,default=35)
    p.add_argument('--population',type=int,default=36)
    args = p.parse_args()
    base = json.loads((args.output/'motor.json').read_text())
    initial = np.array([base['parameters'][name] for name in DISTRIBUTION])
    train(args,partial(evaluate,base=np.array(base['frames'])),TRAIN,VALID,initial,
          floor_ratio=.08,policy_file='loaded.json',log_file='loaded_training.json')
