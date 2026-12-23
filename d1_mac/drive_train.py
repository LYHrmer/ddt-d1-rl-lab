"""Learn axle-specific wheel compensation and rear-leg progression on four risers."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from . import advance_train as prev
from . import balance_train as balance
from .advance_audit import ProgressAudit, progress
from .advance_diagnose import FrontAudit
from .advance_policy import KNOTS, SHAPE, blend, save
from .balance_load import LoadAudit
from .balance_train import LIMIT, read
from .d435_run import digest
from .mixed_eval import write_csv

BASELINE = Path(__file__).parent/'results/balance/balance.npz'
SEED = 261401
BANDS = {'low':(.45,.55,8),'focus':(.57,.61,5),'mid':(.55,.75,3)}
PAIRS = sum(group[2] for group in BANDS.values())


def initial():
    # Physical units from pilot perturbations. All of these entries remain trainable.
    w = read(BASELINE)
    w[0,2,1] -= .70/LIMIT[2]   # front wheel, pitch rate
    w[0,5,2] += 1.10/LIMIT[5]  # rear wheel, velocity error
    w[0,4,5] -= .009/LIMIT[4]  # rear knee swing
    w[0,0,5] += .003/LIMIT[0]  # front hip swing
    w[1,1,3] -= .012/LIMIT[1]  # front knee return
    w[1,1,4] -= .010/LIMIT[1]  # front knee preparation
    return w


class DriveAudit(FrontAudit, ProgressAudit, LoadAudit):
    """Compose the same 2 ms contact audits and 20 ms position traces used in testing."""


def motion(row,steps,xs):
    r = balance.motion(row,steps,xs)
    r.update(wheel2=progress(row['positions'],steps[1])['rear2_wheel_dx180_mm'],jx3=row['front3_jx_ns'],
             rear2_ms=row['rear2_precontact_ms'],load_gap=row['gap_pct'],
             instant_gap=row['instant_gap_pct'])
    return r


def score(r,steps,cmd):
    # Limit propulsion credit to the displacement expected during the measured window.
    target = 180.*cmd
    travel = [min(1.,max(0.,(r[f'dx{i}'] or 0.)/target)) for i in range(1,5)]
    reward = 5.*sum(travel)+7.*min(travel)
    reward += 6.*sum(s['crossed'] for s in steps)+2.*sum(s['active'] for s in steps)
    if not r['park'] or r['actual'] is None:
        return reward-100.
    low = blend(cmd)[0]
    mid = max(0.,min(1.,(cmd-.55)/.02,(.75-cmd)/.08))
    wheel = min(1.,max(0.,(r['wheel2'] or 0.)/(1.5*target)))
    reward += mid*(12.*travel[1]+13.*wheel-.19*max(0.,-r['jx3'])-.03*r['rear2_ms'])
    reward += 26.*r['active']+16.*r['hit']+min(1.,r['air']/60.)+min(1.,r['support']/80.)
    err = abs(r['bias'])
    reward -= (1.15+1.15*low)*err+2.4*max(0.,err-4.)+.55*low*max(0.,r['bias'])
    # Separate support before crossing from alternating load on the full speed window.
    reward -= (.05+.09*low)*r['up']+.012*r['normal']
    reward -= (.06+.20*low)*r['rear']+.065*r['up2']
    reward -= low*(.075*r['front1']+.045*r['peak']+.08*r['load_gap']+.22*r['instant_gap'])
    reward -= (5.2-3.8*low)*max(0.,r['pitch']-10.)
    reward -= (74.+240.*low)*r['std']+(4.+12.*low)*r['span']
    reward -= low*(11.*max(0.,r['maximum']-cmd-.18)+280.*max(0.,r['std']-.145))
    reward -= .12*max(0.,1.-r['edge'])
    return reward


def paired(task):
    return prev.paired(task,observe=motion,objective=score,audit_type=DriveAudit)


def sample(rng,band,i,step,queue):
    lo,hi,_ = BANDS[band]
    if i==1 and queue:
        r = min((queue[int(rng.integers(len(queue)))] for _ in range(6)),key=lambda x:x['reward'])
        return (rng.uniform(max(lo,r['speed']-.006),min(hi,r['speed']+.006)),
                rng.uniform(max(-.35,r['x']-.04),min(.35,r['x']+.04)),r['seed'],r['episode'])
    seed = 41+(step+i)%3
    if band=='focus' and i in (0,2):
        # Randomize camera approach phase around the previously observed #5180 delays.
        return rng.uniform(.574,.587),rng.uniform(-.155,-.025),42 if i==0 else seed,0
    if i==0:
        width = .10*(hi-lo)
        lo,hi = (lo,lo+width) if step%2 else (hi-width,hi)
    return rng.uniform(lo,hi),rng.uniform(-.35,.35),seed,0


def train(out,jobs,updates=64):
    if min(jobs,updates)<1:
        raise ValueError('Expected positive update and worker counts')
    out.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(SEED)
    w = initial()
    save(out/'initial.npz',w)
    m,v = np.zeros((2,*SHAPE))
    logs,rows = [],[]
    queues = {k:deque(maxlen=80) for k in BANDS}
    scale = np.ones(SHAPE)
    scale[:,2::3] = 6.0
    scale[:,[1,4]] = .61
    scale[1] *= .76
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for step in range(1,updates+1):
            f = (updates-step)/max(1,updates-1)
            sigma,lr = .002+.010*f,.0009+.0049*f
            eps = rng.standard_normal((PAIRS,*SHAPE))
            tasks = []
            for band,(_,_,count) in BANDS.items():
                for i in range(count):
                    spec = sample(rng,band,i,step,queues[band])
                    tasks.append((spec,band,w,scale*sigma*eps[len(tasks)]))
            result = list(pool.map(paired,tasks))
            diff = np.array([a['reward']-b['reward'] for a,b in result])
            coeff = np.array([blend(a['speed'])[:2] for a,b in result])
            grad = np.einsum('i,ij,ijkl->jkl',np.tanh(diff/3.5),coeff,eps)/PAIRS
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
            for band in BANDS:
                for key in ('pitch','bias','std','span','front','rear','gap','up','dx2','wheel2','load_gap','instant_gap'):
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
                bands={b:sum(r['band']==b for r in rows) for b in BANDS},
                early=sum(r['early'] for r in rows),retries=sum(bool(r['source']) for r in rows),
                seconds=round(time.monotonic()-start,2))
    (out/'training.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--updates',type=int,default=64)
    args = parser.parse_args()
    train(args.out,args.jobs,args.updates)
