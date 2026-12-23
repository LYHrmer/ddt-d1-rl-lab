"""CPU mirrored policy search with identical terrain and sensor draws for +/- rollouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .d435_run import digest
from .drive_stall import approaches, PROBES
from .drive_train import motion, score
from .elevation_policy import SIZE
from .elevation_train import development as old_development
from .mixed_eval import write_csv
from .robust_env import BASELINE, run_episode, MODES, SIGMA_MM, DROP, BIAS_DEG, JITTER_DEG, RISE_MM, TREAD_MM
from .robust_policy import VERSION
from .smooth_policy import LIMIT, SHAPE

SEED = 261601
N = int(np.prod(SHAPE))
PAIRS = 8


def base():
    with np.load(BASELINE,allow_pickle=False) as f:
        return np.r_[f['advance'].ravel(),f['elevation']]


def parameters():
    # Scale in action units. A warm start from a small development-only sweep
    # on rear swing and preparation. Both speed anchors remain trainable.
    w = base()
    a = w[:N].reshape(SHAPE)
    a[:,1,4] += .012/LIMIT[1]
    a[:,4,4] += .014/LIMIT[4]
    a[:,4,5] -= .007/LIMIT[4]
    a[:,4,3] -= .005/LIMIT[4]
    a[:,3,5] -= np.array([.006,.002])/LIMIT[3]
    scale = np.ones_like(a)*.0015
    scale[:,2::3] = .045
    scale[:,0,3:6] = .002
    scale[:,1,3:6] = .004
    scale[:,3,3:6] = .0027
    scale[:,4,3:6] = .004
    return w, np.r_[(scale/LIMIT[None,:,None]).ravel(),np.full(SIZE,.007)]


def save(path,w):
    if w.shape!=(N+SIZE,) or not np.isfinite(w).all():
        raise ValueError('Invalid policy')
    with np.load(BASELINE,allow_pickle=False) as f:
        data = dict(f)
    data.update(advance=w[:N].reshape(SHAPE),elevation=w[N:],robust_version=VERSION)
    np.savez(path,**data)


def scenario(rng,step):
    history = list(approaches())[:2]
    for i,(lo,hi) in enumerate([(.45,.55),(.45,.55),(.55,.69),(.55,.75),
                                 (.75,.8),(.57,.64),(.607,.62),(.607,.62)]):
        mode = ('clean','combined','sensor','terrain','combined','sensor','combined','clean')[i]
        if i in (1,2,3,4,5):
            mode = MODES[(i+step)%4]
        seed,v,x = 41+(step+i)%3,rng.uniform(lo,hi),rng.uniform(-.35,.35)
        if i in (6,7):
            _,(_,seed,v,x) = history[(step+i)%2]
            v += rng.uniform(-.002,.002)
            x += rng.uniform(-.006,.006)
        yield 'train',mode,seed,v,x,int(rng.integers(10**8,10**9))


def validation():
    rng = np.random.default_rng(SEED+1)
    for center,(_,seed,v,x) in approaches():
        if center in PROBES:
            yield 'grid','clean',seed,v,x,0
    for name,seed,v,x in old_development():
        if name in ('known-5180','known-3353'):
            yield 'history','clean',seed,v,x,0
    for i in range(60):
        mode = ('clean','sensor','combined','terrain','combined','clean')[i%6]
        lo,hi = ((.45,.55),(.55,.75),(.60,.625),(.75,.8),(.56,.62))[(i//6)%5]
        yield 'dev',mode,41+i%3,rng.uniform(lo,hi),rng.uniform(-.35,.35),int(rng.integers(10**8,10**9))


def rollout(task):
    path,name,w,sign,spec = task
    group,mode,seed,v,x,j = spec
    def load(d):
        d.lift.prior.weight = w[:N].reshape(SHAPE)
        cut = N+d.lift.encoder.size
        d.lift.encoder[:] = w[N:cut].reshape(d.lift.encoder.shape)
        d.lift.head[:] = w[cut:].reshape(d.lift.head.shape)
    row,steps,_ = run_episode(path,seed,v,x,scenario=mode,noise_seed=j,
                              configure=load if w is not None else None)
    r = motion(row,steps,row['xs'])
    reward = score(r,steps,v)
    if r['active'] and r['actual'] is not None:
        reward -= .45*r['rear']+.08*r['front']+.14*max(0.,-r['jx3'])
        reward -= .05*r['rear2_ms']+.26*max(0.,4.-r['edge2'])+.26*max(0.,4.-r['edge3'])
        reward -= 1.4*max(0.,abs(r['bias'])-2.)+1.7*(not r['hit'])
    else:
        reward -= 50.
    return dict(name=name,sign=sign,group=group,scenario=mode,seed=seed,speed=v,x=x,noise_seed=j,
                dropped=row['dropped_frames'],reward=reward,**r)


def rank(rows):
    # Never improve support by keeping the car stuck. Preserve historical and clean
    # approaches, then count disturbed failures and minimize support + speed costs.
    def misses(rs):
        return sum(not r['hit'] for r in rs)
    hard = [r for r in rows if r['group']!='dev']
    dev = [r for r in rows if r['group']=='dev']
    cost = [r['rear']+.18*r['front']+2.*abs(r['bias'])+25.*r['std']+
            .75*r['pitch']+.4*max(0.,4.-r['edge3']) if r['hit'] else 100. for r in dev]
    return [misses(hard),misses([r for r in dev if r['scenario']=='clean']),misses(dev),
            sum(not r['hit'] or abs(r['bias'])>5. for r in rows),float(np.mean(cost))]


def train(root,jobs,updates=32):
    if min(updates,jobs)<1:
        raise ValueError('Expected positive counts')
    root.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(SEED)
    first,scale = parameters()
    path = root/'initial.npz'
    save(path,first)
    delta,m,s = np.zeros((3,len(first)))
    start = time.monotonic()
    logs,checkpoints = [],[path]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(1,updates+1):
            rate = (updates-i)/max(1,updates-1)
            noise = rng.normal(size=(PAIRS,len(first)))
            tasks = [(path,i,first+scale*(delta+sign*(.45+.65*rate)*e),sign,spec)
                     for e,spec in zip(noise,scenario(rng,i)) for sign in (1,-1)]
            rows = list(pool.map(rollout,tasks))
            logs.extend(rows)
            diff = np.array([a['reward']-b['reward'] for a,b in zip(rows[::2],rows[1::2])])
            g = (np.tanh(diff/5.)[:,None]*noise).mean(0)
            if not np.isfinite(g).all():
                raise FloatingPointError('Nonfinite policy gradient')
            m,s = .75*m+.25*g,.98*s+.02*g*g
            delta = np.clip(.993*delta+(.06+.19*rate)*(m/(1.-.75**i))/
                            (np.sqrt(s/(1.-.98**i))+1.e-8),-3.,3.)
            if i%8==0 or i==updates:
                p = root/f'policy-{i:03}.npz'
                save(p,first+scale*delta)
                checkpoints.append(p)
            if i%4==0 or i==updates:
                write_csv(root/'training.csv',logs)
                print('update',i,'last64 active,hit',sum(r['active'] for r in logs[-64:]),
                      sum(r['hit'] for r in logs[-64:]),round(time.monotonic()-start,1),flush=True)
        elapsed = time.monotonic()-start
        dev = list(validation())
        results,ranks = [],{}
        for p in checkpoints:
            rows = list(pool.map(rollout,[(p,p.stem,None,0,spec) for spec in dev]))
            results.extend(rows)
            ranks[p.stem] = rank(rows)
            print('dev',p.stem,ranks[p.stem],flush=True)
            write_csv(root/'development.csv',results)
    best = min(checkpoints,key=lambda p:ranks[p.stem])
    target = root/'robust.npz'
    shutil.copyfile(best,target)
    report = dict(seed=SEED,dev_seed=SEED+1,jobs=jobs,episodes=len(logs),updates=updates,
                  parameters=N+SIZE,training_s=round(elapsed,2),development_cases=len(dev),
                  selected=best.stem,sha256=digest(target),baseline_sha256=digest(BASELINE),
                  noise=dict(depth_sigma_mm=SIGMA_MM,drop_rate=DROP,angle_bias_deg=BIAS_DEG,
                             angle_std_deg=JITTER_DEG,rise_offset_mm=RISE_MM,tread_offset_mm=TREAD_MM),
                  ranks=ranks)
    (root/'selection.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('selected',best.stem,report['sha256'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--updates',type=int,default=32)
    args = parser.parse_args()
    train(args.out,args.jobs,args.updates)
