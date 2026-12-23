"""Episodic residual training on timed stair approaches with measured wheel support."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from . import pace_train as pt
from .smooth_policy import BASELINE, LEG, DRIVE, SHAPE, LIMIT, SmoothLift, initial, mix, save
from .split_train import BANDS, sample
from .split_audit import SupportAudit
from .smooth_audit import annotate

SEED, PAIRS = 251201, 16


def metrics(row,steps):
    annotate(row, steps)
    data = dict(active=row['active_pass'],park=row['park_pass'],
                hit=row['active_traverse_within_10pct'],actual=row['traverse_mps'],
                bias=row['bias_pct'],pitch=row['max_pitch_deg'],std=row['speed_std_mps'],
                span=row['speed_span_mps'],rmse=row['traverse_rmse_mps'],
                normal=row['total_impulse_ns'],up=row['upward_impulse_ns'],
                air=min(s[a+'_command_air_ms'] for s in steps for a in pt.AXLES),
                support=min(s[a+'_support_ms'] for s in steps for a in pt.AXLES),
                edge=row['min_edge_mm'],missed=row['missed_steps'])
    for n in (2,3):
        data[f'up{n}'] = row[f'rear{n}_upward_impulse_ns']
        data[f'edge{n}'] = row[f'rear{n}_edge_mm']
    return data


def score(r,steps,cmd):
    # A negative margin cannot look good just because the normal force was small.
    total = 8.*r['park'] + 15.*r['active'] + 2.*sum(s['active'] for s in steps)
    if not r['park'] or r['actual'] is None:
        return total-25.
    t = mix(cmd)
    err = abs(r['bias'])/100.
    total += (3.*pt.kernel(err,.041) - 75.*max(0.,err-.063) + 3.*r['hit']
              + 2.*min(1.,r['air']/55.) + min(1.,r['support']/75.))
    # 1.40 m window. Speed SD excludes the average offset penalized above.
    total -= (1.-.50*t)*(.92*max(0.,r['pitch']-11.) + 66.*r['std'] + 4.*r['span'])
    total -= .030*r['up'] + .009*r['normal']
    total -= .13*max(0.,1.-r['edge'])
    for s in steps:
        for a in pt.AXLES:
            total -= .042*max(0.,1.-s[a+'_edge_mm'])
    for n in (2,3):
        total -= t*(.18*max(0.,5.-r[f'edge{n}']) + .16*r[f'up{n}'])
    return total


def initiate(v,x,seed,w):
    world = pt.scene(0.)
    p = pt.Plant(world.model)
    p.reset(x)
    driver = pt.TimingDriver(seed,BASELINE,d435=True)
    driver.lift = SmoothLift(driver.lift,w)
    audit = SupportAudit(p,world.edges,pt.START+round(5./v/pt.DT))
    audit.command,audit.start_x = v,x
    return p,driver,pt.Sensors(audit,True)


def finish(state,w):
    p,driver,sensors = state
    driver.lift.weight = w
    audit = sensors.audit
    early = pt.advance(state,audit.brake_tick+60)
    row = audit.metrics(p,early)
    row['speed'] = audit.command
    data = metrics(row,audit.detail)
    return dict(early=int(early),reward=score(data,audit.detail,audit.command),**data)


def paired(task):
    (v,x,seed,source),band,w,noise = task
    state = initiate(v,x,seed,w)
    until = pt.START+int((2.-x-.97)/v/pt.DT)
    if pt.advance(state,until) or state[1].lift.base.prior.plans or state[1].map.travel>2.-x-.72:
        state = initiate(v,x,seed,w)
    start = dict(speed=v,x=x,seed=seed,source=source,band=band)
    return [dict(**start,sign=sign,**finish(branch,w+sign*noise))
            for sign,branch in ((1,pt.fork(state)),(-1,state))]


def train(out,jobs,updates=80):
    if min(jobs,updates)<1:
        raise ValueError('Expected positive update and worker counts')
    out.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(SEED)
    w = initial()
    save(out/'initial.npz',w)
    m,v = np.zeros((2,*SHAPE))
    logs,rows = [],[]
    queues = {k:deque(maxlen=80) for k in BANDS}
    # Different physical scales. The front and rear wheel channels have no leg-phase inputs.
    scale = np.ones(SHAPE)
    scale[:,2::3] *= 2.4
    scale[:,[1,4]] *= .76
    scale[1] *= .72
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for step in range(1,updates+1):
            f = (updates-step)/max(1,updates-1)
            sigma,lr = .004+.019*f,.0016+.0095*f
            eps = rng.standard_normal((PAIRS,*SHAPE))
            specs = []
            for band,count in zip(BANDS,(7,3,6) if step%2 else (6,4,6)):
                for i in range(count):
                    args = sample(rng,band,i,step,queues[band])
                    specs.append((args,band,w,scale*sigma*eps[len(specs)]))
            result = list(pool.map(paired,specs))
            # Chain the exploration gradient through the same speed interpolation as inference.
            diff = np.array([a['reward']-b['reward'] for a,b in result])
            blend = np.array([mix(a['speed']) for a,b in result])
            coeff = np.stack([1.-blend,blend],axis=1)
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
            for b,keys in [('low',('pitch','std','up','bias')),('fast',('up2','up3','edge2','edge3','bias'))]:
                group = [r for r in batch if r['band']==b and r['active']]
                for k in keys:
                    log[b+'_'+k] = round(float(np.mean([r[k] for r in group])),4) if group else None
            logs.append(log)
            if step%8==0 or step==updates:
                save(out/f'policy-{step:03}.npz',w)
                pt.write_csv(out/'sampled.csv',rows)
                pt.write_csv(out/'learning.csv',logs)
                print(round(time.monotonic()-start,1),log,flush=True)
    info = dict(seed=SEED,updates=updates,pairs=PAIRS,jobs=jobs,episodes=len(rows),
                baseline_sha256=pt.digest(BASELINE),leg=LEG,drive=DRIVE,limits=LIMIT.tolist(),
                bands={b:sum(r['band']==b for r in rows) for b in BANDS},
                early=sum(r['early'] for r in rows),retries=sum(bool(r['source']) for r in rows),
                seconds=round(time.monotonic()-start,2))
    (out/'training.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--updates',type=int,default=80)
    args = p.parse_args()
    train(args.out,args.jobs,args.updates)
