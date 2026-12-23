"""Refine the two advance endpoints with load and speed costs on full rollouts."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from . import advance_train as prev
from .advance_policy import KNOTS, SHAPE, blend, save
from .smooth_policy import LIMIT
from .d435_run import digest
from .mixed_eval import write_csv

BASELINE = Path(__file__).parent/'results/advance/advance.npz'
SEED = 251401
COUNTS = {'low': 8, 'focus': 4, 'mid': 4}
PAIRS = sum(COUNTS.values())


def read(path):
    with np.load(path,allow_pickle=False) as data:
        return data['advance']


def initial():
    # Development probes in physical units. These entries remain trainable.
    w = read(BASELINE)
    w[0,1,4] += .055/LIMIT[1]   # front knee preparation
    w[0,1,5] += .006/LIMIT[1]   # front knee swing
    w[0,0,4] += .017/LIMIT[0]   # front hip preparation
    w[1,1,3] -= .022/LIMIT[1]   # front knee return
    w[1,3,0] -= .012/LIMIT[3]   # rear hip feedback on pitch
    return w


def motion(row,steps,xs):
    r = prev.motion(row,steps,xs)
    f,b = row['front_upward_impulse_ns'],r['rear']
    r.update(front=f,gap=None,peak=None,front1=row['front1_upward_impulse_ns'],
             maximum=row['traverse_max_mps'],minimum=row['traverse_min_mps'])
    if f is not None and b is not None:
        r['gap'] = abs(f-b)
        r['peak'] = max(f,b)
    return r


def score(r,steps,cmd):
    # Keep the original propulsion guard and the measured support requirement.
    target = 180.*cmd
    progress = [min(1.,max(0.,(r[f'dx{i}'] or 0.)/target)) for i in range(1,5)]
    reward = 4.*sum(progress)+7.*min(progress)+6.*progress[1]
    reward += 5.*sum(s['crossed'] for s in steps)+2.*sum(s['active'] for s in steps)
    if not r['park'] or r['actual'] is None:
        return reward-95.
    low = blend(cmd)[0]
    err = abs(r['bias'])
    reward += 26.*r['active']+12.*r['hit']+min(1.,r['air']/60.)+min(1.,r['support']/80.)
    reward -= .57*err+2.5*max(0.,err-5.)
    # A more even split obtained by adding support to the light axle costs more.
    reward -= (.045+.052*low)*r['up']+.012*r['normal']
    reward -= low*(.045*r['gap']+.065*r['peak']+.040*r['front1'])
    reward -= (.035+.036*low)*r['rear']
    reward -= (5.0-3.7*low)*max(0.,r['pitch']-10.)
    reward -= (60.+215.*low)*r['std']+(3.+13.*low)*r['span']
    reward -= low*7.*max(0.,r['maximum']-cmd-.18)
    reward -= .10*max(0.,1.-r['edge'])+.04*r['up2']
    return reward


def paired(task):
    # Same actuator limits, camera history, simulation and velocity knots as advance.
    return prev.paired(task,observe=motion,objective=score)


def train(out,jobs,updates=56):
    if min(jobs,updates)<1:
        raise ValueError('Expected positive update and worker counts')
    out.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(SEED)
    w = initial()
    save(out/'initial.npz',w)
    m,v = np.zeros((2,*SHAPE))
    logs,rows = [],[]
    queues = {k:deque(maxlen=80) for k in COUNTS}
    scale = np.ones(SHAPE)
    scale[:,2::3] = 3.4
    scale[:,[1,4]] = .70
    scale[1] *= .78
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for step in range(1,updates+1):
            f = (updates-step)/max(1,updates-1)
            sigma,lr = .0025+.011*f,.0011+.0054*f
            eps = rng.standard_normal((PAIRS,*SHAPE))
            tasks = []
            for band,count in COUNTS.items():
                for i in range(count):
                    spec = prev.sample(rng,band,i,step,queues[band])
                    tasks.append((spec,band,w,scale*sigma*eps[len(tasks)]))
            result = list(pool.map(paired,tasks))
            diff = np.array([a['reward']-b['reward'] for a,b in result])
            coeff = np.array([blend(a['speed'])[:2] for a,b in result])
            grad = np.einsum('i,ij,ijkl->jkl',np.tanh(diff/3.),coeff,eps)/PAIRS
            m,v = .85*m+.15*grad,.98*v+.02*grad**2
            w += scale*lr*(m/(1-.85**step))/(np.sqrt(v/(1-.98**step))+1.e-8)
            batch = []
            for pair in result:
                for r in pair:
                    record = dict(update=step,episode=len(rows)+1,**r)
                    rows.append(record)
                    batch.append(record)
                    if not r['source']:
                        queues[r['band']].append(record)
            log = dict(update=step,sigma=sigma,lr=lr,active=sum(r['active'] for r in batch),
                       hit=sum(r['hit'] for r in batch),early=sum(r['early'] for r in batch))
            for band in COUNTS:
                for key in ('pitch','bias','std','span','front','rear','gap','up'):
                    vals = [r[key] for r in batch if r['band']==band and r['active'] and r[key] is not None]
                    log[band+'_'+key] = round(float(np.mean(vals)),5) if vals else None
            logs.append(log)
            if step%8==0 or step==updates:
                save(out/f'policy-{step:03}.npz',w)
                write_csv(out/'sampled.csv',rows)
                write_csv(out/'learning.csv',logs)
                print(round(time.monotonic()-start,1),step,log['hit'],*[log[k] for k in
                      ('low_front','low_rear','low_std','low_bias','mid_pitch','focus_pitch')],flush=True)
    info = dict(seed=SEED,updates=updates,pairs=PAIRS,jobs=jobs,episodes=len(rows),
                baseline_sha256=digest(BASELINE),knots=KNOTS,high_frozen=True,
                bands={b:sum(r['band']==b for r in rows) for b in COUNTS},
                early=sum(r['early'] for r in rows),retries=sum(bool(r['source']) for r in rows),
                seconds=round(time.monotonic()-start,2))
    (out/'training.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--updates',type=int,default=56)
    args = parser.parse_args()
    train(args.out,args.jobs,args.updates)
