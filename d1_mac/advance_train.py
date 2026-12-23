"""Episodic policy search with observed propulsion during rear-leg retraction."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from . import pace_train as pt
from .advance_policy import AdvanceLift, BASELINE, KNOTS, SHAPE, blend, initial, save
from .smooth_train import metrics
from .split_audit import SupportAudit
from .timing_eval import Recorder

SEED = 251301
STRATA = {'low': (.45,.55,7), 'focus': (.575,.615,5), 'mid': (.55,.75,4)}
PAIRS = sum(v[2] for v in STRATA.values())


class MotionAudit(SupportAudit):
    """Keep an aligned 50 Hz base trace for the return, never sent to the policy."""
    def __init__(self, p, edges, brake_tick):
        super().__init__(p,edges,brake_tick)
        self.xs = [float(p.d.qpos[0])]

    def record(self,p,action):
        super().record(p,action)
        if self.count % 10 == 0:
            self.xs.append(float(p.d.qpos[0]))


def motion(row, steps, xs):
    result = metrics(row,steps)
    result['rear'] = row['rear_upward_impulse_ns']
    for s in steps:
        flex = s['rear_flex_ms']
        dx = None
        if flex is not None:
            start = flex//20 + 1  # one control tick of motor latency
            if start+9 < len(xs):
                dx = 1000.*(xs[start+9]-xs[start])
        result[f"dx{s['step']}"] = dx
    return result


def score(r,steps,cmd):
    # Reward forward translation after the onset, not extra vertical flight time.
    # Saturate at the desired displacement so speeding cannot buy more credit.
    target = 180.*cmd
    progress = [min(1., max(0., (r[f'dx{i}'] or 0.)/target)) for i in range(1,5)]
    total = 6.*sum(progress)+9.*min(progress)+6.*progress[1]
    total += 5.*sum(s['crossed'] for s in steps)+2.*sum(s['active'] for s in steps)
    if not r['park'] or r['actual'] is None:
        return total-75.
    err = abs(r['bias'])
    total += 25.*r['active']+10.*r['hit']+min(1.,r['air']/55.)+min(1.,r['support']/70.)
    total -= .80*err+2.5*max(0.,err-6.)
    total -= (1.+blend(cmd)[0])*(1.35*r['pitch']+66.*r['std']+4.*r['span'])
    total -= .12*r['rear']+.034*r['up']+.012*r['normal']
    total -= .14*max(0.,1.-r['edge'])
    for s in steps:
        total -= .09*max(0.,4.-s['rear_edge_mm'])+.05*max(0.,-s['front_edge_mm'])
    return total


def initiate(v,x,seed,w, *, audit_type=MotionAudit):
    world = pt.scene(0.)
    p = pt.Plant(world.model)
    p.reset(x)
    d = pt.TimingDriver(seed,BASELINE,d435=True)
    d.lift = AdvanceLift(d.lift,w)
    audit = audit_type(p,world.edges,pt.START+round(5./v/pt.DT))
    audit.command,audit.start_x = v,x
    return p,Recorder(d,'auto'),pt.Sensors(audit,True)


def finish(state,w, *, observe=motion, objective=score):
    p,recorder,sensors = state
    recorder.driver.lift.weight = w
    audit = sensors.audit
    early = pt.advance(state,audit.brake_tick+60)
    row = audit.metrics(p,early)
    row['speed'] = audit.command
    recorder.annotate(row,audit.detail)
    data = observe(row,audit.detail,audit.xs)
    return dict(early=int(early),reward=objective(data,audit.detail,audit.command),**data)


def paired(task, *, observe=motion, objective=score, audit_type=MotionAudit):
    (v,x,seed,source),band,w,noise = task
    state = initiate(v,x,seed,w,audit_type=audit_type)
    driver = state[1].driver
    until = pt.START+int((2.-x-.97)/v/pt.DT)
    if pt.advance(state,until) or driver.lift.base.prior.plans or driver.map.travel>2.-x-.72:
        state = initiate(v,x,seed,w,audit_type=audit_type)
    start = dict(speed=v,x=x,seed=seed,source=source,band=band)
    return [dict(**start,sign=sign,**finish(branch,w+sign*noise,observe=observe,objective=objective))
            for sign,branch in ((1,pt.fork(state)),(-1,state))]


def sample(rng,band,i,step,queue):
    lo,hi,_ = STRATA[band]
    if i==1 and queue:
        # Rebuild the full approach with fresh timing, retaining its speed stratum.
        r = min((queue[int(rng.integers(len(queue)))] for _ in range(6)),key=lambda x:x['reward'])
        return (rng.uniform(max(lo,r['speed']-.006),min(hi,r['speed']+.006)),
                rng.uniform(max(-.35,r['x']-.04),min(.35,r['x']+.04)),r['seed'],r['episode'])
    seed = 41+(step+i)%3
    if band=='focus' and i==0:
        return rng.uniform(.585,.597),rng.uniform(-.01,.13),seed,0
    if i==0:
        width = .10*(hi-lo)
        lo,hi = (lo,lo+width) if step%2 else (hi-width,hi)
    return rng.uniform(lo,hi),rng.uniform(-.35,.35),seed,0


def train(out,jobs,updates=56):
    if min(jobs,updates)<1:
        raise ValueError('Expected positive update and worker counts')
    out.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(SEED)
    w = initial()
    save(out/'initial.npz',w)
    m,v = np.zeros((2,*SHAPE))
    logs,rows = [],[]
    queues = {k:deque(maxlen=80) for k in STRATA}
    # Different physical scales. The front and rear wheel channels have no leg-phase inputs.
    scale = np.ones(SHAPE)
    scale[:,2::3] *= 2.9
    scale[:,[1,4]] *= .68
    scale[1] *= .90
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for step in range(1,updates+1):
            f = (updates-step)/max(1,updates-1)
            sigma,lr = .003+.013*f,.0014+.0065*f
            eps = rng.standard_normal((PAIRS,*SHAPE))
            specs = []
            for band,(_,_,count) in STRATA.items():
                for i in range(count):
                    args = sample(rng,band,i,step,queues[band])
                    specs.append((args,band,w,scale*sigma*eps[len(specs)]))
            result = list(pool.map(paired,specs))
            # Give each endpoint extra weight on samples near its command range.
            diff = np.array([a['reward']-b['reward'] for a,b in result])
            coeff = np.array([blend(a['speed'])[:2] for a,b in result])
            grad = np.einsum('i,ij,ijkl->jkl',np.tanh(diff/2.5),coeff,eps)/PAIRS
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
            for b,keys in [('low',('pitch','std','rear','bias')),('focus',('dx2','up2','bias'))]:
                group = [r for r in batch if r['band']==b and r['active']]
                for k in keys:
                    vals = [r[k] for r in group if r[k] is not None]
                    log[b+'_'+k] = round(float(np.mean(vals)),4) if vals else None
            logs.append(log)
            if step%8==0 or step==updates:
                save(out/f'policy-{step:03}.npz',w)
                pt.write_csv(out/'sampled.csv',rows)
                pt.write_csv(out/'learning.csv',logs)
                print(round(time.monotonic()-start,1),log,flush=True)
    info = dict(seed=SEED,updates=updates,pairs=PAIRS,jobs=jobs,episodes=len(rows),
                baseline_sha256=pt.digest(BASELINE),knots=KNOTS,high_frozen=True,
                bands={b:sum(r['band']==b for r in rows) for b in STRATA},
                early=sum(r['early'] for r in rows),retries=sum(bool(r['source']) for r in rows),
                seconds=round(time.monotonic()-start,2))
    (out/'training.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--updates',type=int,default=56)
    args = p.parse_args()
    train(args.out,args.jobs,args.updates)
