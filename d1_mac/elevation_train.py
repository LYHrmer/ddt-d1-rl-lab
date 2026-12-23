"""Small CPU run of mirrored episodic policy search for the map-only residual."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import time
import numpy as np

from .d435_run import digest
from .drive_train import DriveAudit, motion, score
from .drive_audit import cases
from .elevation_policy import BASELINE, HIDDEN, INPUT, SIZE, initial, save
from .mixed import episode, START, DT
from .mixed_eval import write_csv
from .random_select import scene
from .timing import TimingDriver
from .timing_eval import Recorder

SEED = 261502
KNOWN = (4706,5453,5180,3353)
PAIRS = 8


def rollout(task):
    path,w,spec,name,sign = task
    band,seed,v,x = spec
    driver = TimingDriver(seed,path,d435=True)
    if w is not None:
        driver.lift.encoder[:] = w[:HIDDEN*INPUT].reshape(HIDDEN,INPUT)
        driver.lift.head[:] = w[HIDDEN*INPUT:].reshape(6,HIDDEN)
    recorder = Recorder(driver,'auto')
    row,steps,_ = episode(scene(0.),recorder,v,START+round(5./v/DT),x,audit_type=DriveAudit)
    recorder.annotate(row,steps)
    r = motion(row,steps,row.pop('xs'))
    reward = score(r,steps,v)
    if r['active'] and r['actual'] is not None:
        # Bound credit for advance. Preserve the front-wheel clearance at next contact.
        reward -= .12*max(0.,-r['jx3'])+.025*r['rear2_ms']+.045*r['rear']
        reward -= .07*max(0.,3.-r['edge2'])+.07*max(0.,3.-r['edge3'])
    return dict(name=name,sign=sign,band=band,seed=seed,speed=v,x=x,reward=reward,**r)


def sample(rng,step):
    for i,(band,lo,hi) in enumerate([('low',.45,.55)]*2+[('mid',.55,.75)]*2+
                                     [('fast',.75,.8),('focus',.57,.63)]):
        yield band,41+(step+i)%3,rng.uniform(lo,hi),rng.uniform(-.35,.35)
    # Jitter previously missed approaches, never pass the trajectory index to the actor.
    history = dict(cases(True))
    for i in KNOWN[:2]:
        _,v,_,seed,x = history[i]
        yield 'hard',seed,v+rng.uniform(-.0008,.0008),x+rng.uniform(-.002,.002)


def development():
    rng = np.random.default_rng(SEED+1)
    for i in KNOWN:
        _,v,_,seed,x = dict(cases(True))[i]
        yield f'known-{i}',seed,v,x
    for seed in (41,42,43):
        for band,lo,hi in [('low',.45,.55),('mid',.55,.75),('fast',.75,.8),('focus',.57,.63)]:
            for i in (0,1):
                yield band,seed,lo+(hi-lo)*(i+rng.random())/2.,rng.uniform(-.35,.35)
    for i in KNOWN[:2]:
        _,v,_,seed,x = dict(cases(True))[i]
        for _ in range(3):
            yield 'hard',seed,v+rng.uniform(-.001,.001),x+rng.uniform(-.003,.003)


def rank(rows):
    mandatory = [r for r in rows if r['band'].startswith('known')]
    return [sum(not r['active'] for r in rows),sum(not r['hit'] for r in rows),
            sum(not r['hit'] for r in mandatory),
            sum(not r['hit'] or abs(r['bias'])>5 for r in rows),
            -float(np.mean([r['reward'] for r in rows]))]


def train(root,jobs,updates=24):
    if updates<1 or jobs<1:
        raise ValueError('Expected positive counts')
    root.mkdir(parents=True,exist_ok=False)
    path = root/'initial.npz'
    w = initial()
    save(path,w)
    rng = np.random.default_rng(SEED)
    start = time.monotonic()
    m,s = np.zeros((2,SIZE))
    logs = []
    checkpoints = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for step in range(1,updates+1):
            f = (updates-step)/max(1,updates-1)
            noise = rng.normal(size=(PAIRS,SIZE))
            tasks = [(path,w+sign*(.012+.035*f)*e,spec,step,sign)
                     for e,spec in zip(noise,sample(rng,step)) for sign in (1,-1)]
            rows = list(pool.map(rollout,tasks))
            logs.extend(rows)
            diff = np.array([a['reward']-b['reward'] for a,b in zip(rows[::2],rows[1::2])])
            # Explicit reduction avoids platform BLAS flags on this short vector.
            g = (np.tanh(diff/3.)[:,None]*noise).mean(0)
            if not np.isfinite(g).all():
                raise FloatingPointError('Nonfinite policy gradient')
            m,s = .85*m+.15*g,.98*s+.02*g*g
            w += (.002+.009*f)*(m/(1.-.85**step))/(np.sqrt(s/(1.-.98**step))+1.e-8)
            if step%4==0 or step==updates:
                target = root/f'policy-{step:03}.npz'
                save(target,w)
                checkpoints.append(target)
                write_csv(root/'training.csv',logs)
                print('update',step,'recent active, speed',sum(r['active'] for r in logs[-64:]),
                      sum(r['hit'] for r in logs[-64:]),round(time.monotonic()-start,1),flush=True)
        elapsed = time.monotonic()-start
        dev = list(development())
        results = list(pool.map(rollout,[(p,None,spec,p.stem,0)
                                        for p in checkpoints for spec in dev]))
    write_csv(root/'development.csv',results)
    ranks = {p.stem:rank([r for r in results if r['name']==p.stem]) for p in checkpoints}
    best = min(checkpoints,key=lambda p:ranks[p.stem])
    destination = root/'elevation.npz'
    shutil.copyfile(best,destination)
    info = dict(seed=SEED,development_seed=SEED+1,updates=updates,episodes=len(logs),
                training_s=round(elapsed,2),jobs=jobs,parameters=SIZE,known=KNOWN,
                development_cases=len(dev),ranks=ranks,selected=best.stem,
                baseline_sha256=digest(BASELINE),sha256=digest(destination))
    (root/'selection.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print(info,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=6)
    parser.add_argument('--updates',type=int,default=24)
    args = parser.parse_args()
    train(args.out,args.jobs,args.updates)
