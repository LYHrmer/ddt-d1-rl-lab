"""Mirrored episodic policy search on a balanced set of full approaches."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from . import pace_train as pt
from .split_policy import BASELINE, DRIVE, FEATURES, SIZES, TIMING, SplitLift, initial, save

SEED = 240601
BANDS = {'low': (.45, .55), 'mid': (.55, .75), 'fast': (.75, .80)}
PAIRS = 16


def score(row, steps, cmd, fine):
    total = (6.*row['park_pass'] + 10.*row['active_pass'] + 2.*row['steps_active']
             - 10.*(1-row['clean']))
    quality = [pt.quality(s, a) for s in steps for a in pt.AXLES]
    total += .45*sum(quality) + min(quality)
    if row['traverse_s'] is None or not row['complete']:
        return total
    error = abs(row['traverse_mps']/cmd - 1.)
    # Use a relative tolerance so a 0.05 m/s deviation matters more at 0.45 than 0.8.
    width = .045 if fine else .074
    total += (4.*pt.kernel(error, width) - 12.*max(0., error-.08)
              + 1.5*pt.kernel(row['stair_mps']/cmd-1., .12)
              + 3.*pt.kernel(row['traverse_rmse_mps'], .16))
    impulses = [s[a+'_impulse_ns'] for s in steps for a in pt.AXLES]
    total -= .027*sum(impulses) + .014*max(impulses)
    air = min(s[a+'_command_air_ms'] for s in steps for a in pt.AXLES)
    support = min(s[a+'_support_ms'] for s in steps for a in pt.AXLES)
    total += 2.*min(1.,air/46.) + min(1.,support/50.)
    return total + 1.4*pt.kernel(max(0., row['max_pitch_deg']-12.), 4.)


def sample(rng, band, idx, step, queue):
    # Keep difficult starts within their own stratum. Replay the *entire* trial
    # with a small jitter so repeated failures do not all have the same phase.
    low, high = BANDS[band]
    if idx == 1 and queue:
        hardest = sorted(queue, key=lambda r:r['reward'])[:max(1,len(queue)//5)]
        case = hardest[int(rng.integers(len(hardest)))]
        speed = rng.uniform(max(low,case['speed']-.009), min(high,case['speed']+.009))
        x = rng.uniform(max(-.35,case['x']-.04), min(.35,case['x']+.04))
        return speed, x, case['seed'], case['episode']
    if idx == 0:
        # Explicitly cover both ends of each command interval over successive batches.
        width = .12*(high-low)
        low, high = (low,low+width) if step%2 else (high-width,high)
    v,x = pt.stair_case(rng,(low, high))
    return v, x, 41+(idx+step)%3, 0


def paired(task):
    (speed, x, seed, source), band, w, noise, fine = task
    def reset():
        state = pt.initiate(speed, x, seed, np.zeros(pt.SHAPE))
        driver = state[1]
        driver.lift = SplitLift(driver.lift.prior, w)
        return state
    # Share only a prefix before any confirmed plan, retaining IMU, camera and FIFO.
    state = reset()
    until = pt.START+int((2.-x-.97)/speed/pt.DT)
    if pt.advance(state,until) or state[1].lift.prior.plans or state[1].map.travel>2.-x-.72:
        state = reset()
    start = dict(speed=speed, x=x, seed=seed, source=source, band=band)
    return [dict(**start, sign=sign,
                 **pt.finish(branch,w+sign*noise,refine=fine,objective=score))
            for sign,branch in ((1,pt.fork(state)),(-1,state))]


def train(out, jobs=8, updates=96, seed=SEED):
    if updates<1 or jobs<1:
        raise ValueError('Expected positive updates and worker count')
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    w = initial()
    m,v = np.zeros((2,w.size))
    # Wheel and timing changes carry different physical units from joint offsets.
    scale = np.repeat([1.45, .78, 1.1], SIZES)
    logs, rows = [], []
    queues = {k:deque(maxlen=80) for k in BANDS}
    save(out/'initial.npz',w)
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for step in range(1,updates+1):
            f = (updates-step)/max(1,updates-1)
            fine = f < .5
            std, lr = .004+.022*f, .0012+.010*f
            eps = rng.standard_normal((PAIRS,w.size))
            tasks = []
            for band,n in zip(BANDS, (8,4,4) if not fine else (6,6,4)):
                for i in range(n):
                    spec = sample(rng,band,i,step,queues[band])
                    tasks.append((spec,band,w,scale*std*eps[len(tasks)],fine))
            # Long trajectories first, keep perturbations paired with the original order.
            order = sorted(range(PAIRS),key=lambda i:tasks[i][0][0])
            results = dict(zip(order,pool.map(paired, [tasks[i] for i in order])))
            delta = np.array([a['reward']-b['reward'] for a,b in map(results.get,range(PAIRS))])
            grad = np.einsum('i,ij->j', np.tanh(delta/2.), eps) / PAIRS
            m, v = .85*m+.15*grad, .98*v+.02*grad**2
            w += scale*lr*(m/(1-.85**step))/(np.sqrt(v/(1-.98**step))+1e-8)
            batch = []
            for i in range(PAIRS):
                for r in results[i]:
                    row = dict(update=step,episode=len(rows)+1,**r)
                    rows.append(row)
                    batch.append(row)
                    if not row['source']:
                        queues[row['band']].append(row)
            log = dict(update=step, std=std, lr=lr, active=sum(r['active'] for r in batch),
                       early=sum(r['early'] for r in batch),
                       reward=round(float(np.mean([r['reward'] for r in batch])),3))
            for band in BANDS:
                group = [r for r in batch if r['band']==band and r['active']]
                hit = sum(abs(r['speed_mps']/r['speed']-1.)<=.1 for r in group)
                log[band+'_hit'] = hit
                for k,values in [('bias',[r['speed_mps']-r['speed'] for r in group]),
                                 ('ns',[r['front_ns']+r['rear_ns'] for r in group])]:
                    log[band+'_'+k] = round(float(np.mean(values)),4) if values else None
            logs.append(log)
            if step%8==0 or step==updates:
                save(out/f'policy-{step:03}.npz',w)
                print(round(time.monotonic()-start,1),log,flush=True)
                pt.write_csv(out/'learning.csv',logs)
                pt.write_csv(out/'sampled.csv',rows)
    info = dict(seed=seed,jobs=jobs,updates=updates,pairs=PAIRS,episodes=len(rows),
                bands={b:sum(r['band']==b for r in rows) for b in BANDS},
                retries=sum(bool(r['source']) for r in rows),early=sum(r['early'] for r in rows),
                baseline=pt.digest(BASELINE),drive=DRIVE,legs=FEATURES,timing=TIMING,
                seconds=round(time.monotonic()-start,2))
    (out/'training.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--updates',type=int,default=96)
    args = p.parse_args()
    train(args.out,args.jobs,args.updates)
