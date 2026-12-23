"""Paired episodic policy search for uncertain edge timing and exit speed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from .confidence_policy import BASELINE, PLAN, SIZE, save
from .confidence_trace import rear_issue
from .d435_run import digest
from .drive_train import motion
from .mixed_eval import write_csv
from .robust_env import run_episode
from .transfer_audit import get_case
from .transfer_train import HandoverAudit, exchange, spec

SEED, PAIRS = 261801, 12


class TargetAudit(HandoverAudit):
    """Reward only the intended fourth front and third rear landing surfaces."""
    def tread_contact(self,ms,c,wheel,j):
        platform = c.geom2 if c.geom1==wheel else c.geom1
        if self.platforms[platform]==3-j//2:
            super().tread_contact(ms,c,wheel,j)

    def metrics(self,p,term):
        return super().metrics(p,term) | dict(jx4=self.front[self.stairs[3]])


def parameters():
    # Short-tread timing and departure-control pilot sweeps, in normalized units.
    w = np.zeros(SIZE)
    w[[0,1,3,5]] = -1.,.12,.15,.08
    w[PLAN:] = [.08,1.15,0.,-.56,1.08,0.,-.70,1.,0.]
    scale = np.r_[np.tile([.14,.09,.06,.09,.075,.12,.07,.07],4),
                  np.tile([.14,.21,.10],3)]
    return w,scale


def anchor(n):
    return get_case('combined' if n>=6264 else 'old_combined',n)


def nearby(m,rng,keep):
    return spec(m,'near',dv=rng.uniform(-.012,.012),dx=rng.uniform(-.03,.03),
                imu=None if keep else int(rng.integers(10**7,10**9)))


def sample(rng,i):
    for n,keep in ((6350,True),(6350,False),(6300,False),(6083 if i%2 else 6082,False)):
        yield nearby(anchor(n),rng,keep)
    for j,(lo,hi) in enumerate(((.45,.55),(.45,.55),(.55,.75),(.6,.66),(.60,.64),
                                (.55,.75),(.75,.8),(.75,.8))):
        mode = ('combined','terrain','sensor','combined','clean','depth','clean','combined')[j]
        noise = int(rng.integers(10**7,10**9))
        yield 'random',mode,41+(j+i)%3,rng.uniform(lo,hi),rng.uniform(-.35,.35),noise,noise


def development():
    rng = np.random.default_rng(SEED+1)
    for n in (6350,6300,6083,6082):
        yield spec(anchor(n),'original')
    for mode in ('terrain','clean'):
        yield spec(get_case(mode,6350),'original')
    yield spec(get_case('old_terrain',6082),'original')
    for n,count in ((6350,14),(6300,6),(6083,6),(6082,6)):
        for j in range(count):
            yield nearby(anchor(n),rng,j%2==0)
    for mode,count in [('clean',24),('sensor',12),('depth',8),('terrain',12),('combined',24)]:
        for i in range(count):
            lo,hi = ((.45,.55),(.55,.75),(.60,.64),(.75,.8))[i%4]
            seed = int(rng.integers(10**7,10**9))
            yield 'dev',mode,41+i%3,rng.uniform(lo,hi),rng.uniform(-.35,.35),seed,seed


def measure(row,steps,v):
    r = motion(row,steps,row['xs'])
    issue = rear_issue(row,steps)
    gap,front,rear = exchange(row['tread'],dict(rear_flex_ms=issue))
    start = issue+20 if issue is not None else -200
    a,b = (row['positions'].get(t) for t in (start,start+180))
    dx,wheel = [1000.*(b[i]-a[i]) if a and b else None for i in (0,1)]
    # All contact and position signals remain in the simulator-side objective.
    r.update(gap3_ms=gap,target_front_ns=front,target_rear_ns=rear,jx4=row['jx4'],
             third_dx_mm=dx,third_wheel_mm=wheel,front4_mm=steps[3]['front_edge_mm'],
             rear3_contact_ms=steps[2]['rear_precontact_ms'])
    progress = min(1.,(dx or 0.)/(180.*v))+min(1.,(wheel or 0.)/(240.*v))
    reward = 8.*sum(s['crossed'] for s in steps)+5.*sum(s['active'] for s in steps)
    reward += 5.*progress+3.*min(1.,(front or 0.)/22.)+2.*min(1.,(rear or 0.)/14.)
    reward -= .055*(gap if gap is not None else 180)+.19*min(150.,max(0.,-row['jx4']))
    reward -= .025*r['rear3_contact_ms']
    if not r['active'] or r['actual'] is None:
        reward -= 85.
    else:
        err = abs(r['bias'])
        reward -= 4.8*err+3.*max(0.,err-2.)+8.*max(0.,err-5.)
        reward -= .34*r['rear']+.08*r['front']+54.*r['std']+1.2*max(0.,r['pitch']-13.)
        reward -= .35*max(0.,3.-r['front4_mm'])
        fast = min(1.,max(0.,(v-.68)/.07))
        for k,z in ((2,28.),(3,23.)):
            reward -= (.24+.48*fast)*max(0.,3.+fast*(z-3.)-r[f'edge{k}'])
            reward -= fast*r[f'up{k}']
    return dict(reward=float(reward),**r)


def rollout(task):
    path,name,w,sign,s = task
    group,mode,seed,v,x,j,sensor = s
    row,steps,_ = run_episode(path,seed,v,x,scenario=mode,noise_seed=j,sensor_seed=sensor,
        configure=(lambda d:d.lift.set_confidence(w)) if w is not None else None,
        audit_type=TargetAudit)
    return dict(name=name,sign=sign,group=group,scenario=mode,seed=seed,speed=v,x=x,
                noise_seed=j,sensor_seed=sensor,**measure(row,steps,v))


def rank(rows):
    orig = [r for r in rows if r['group']=='original']
    clean = [r for r in rows if r['scenario']=='clean']
    fast = [r for r in clean if r['speed']>=.75 and r['hit']]
    miss = lambda rs:sum(not r['hit'] for r in rs)
    deficit = sum(max(0.,goal-float(np.mean([r[k] for r in fast])))
                  for k,goal in [('edge2',27.),('edge3',21.)]) if fast else 100.
    cost = sum(4.*abs(r['bias'])+.3*r['rear']+.055*r['front']+.1*max(0.,-r['jx4'])
               +.027*r['gap3_ms']+28.*r['std'] if r['hit'] else 90. for r in rows)/len(rows)
    return [miss(orig),miss(clean),sum(not r['park'] for r in rows),int(deficit>2.),
            miss(rows),sum(not r['hit'] or abs(r['bias'])>5. for r in rows),
            float(cost+deficit)]


def train(root,jobs,updates=40):
    if min(jobs,updates)<1:
        raise ValueError('Positive worker and update counts required')
    root.mkdir(exist_ok=False,parents=True)
    w,scale = parameters()
    initial = root/'initial.npz'
    save(initial,w)
    rng = np.random.default_rng(SEED)
    delta,m,s = np.zeros((3,SIZE))
    start = time.monotonic()
    logs,checks,devlogs,ranks = [],[],[],{}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(1,updates+1):
            f = (updates-i)/max(1,updates-1)
            eps = rng.normal(size=(PAIRS,SIZE))
            cases = list(sample(rng,i))
            # Do not attribute a high-speed return to the frozen swing head.
            for e,case in zip(eps,cases,strict=True):
                if case[3]>=.75:
                    e[:PLAN] = 0.
                if case[3]>=.60:
                    e[PLAN:PLAN+3] = 0.
                if case[3]<=.68:
                    e[-3:] = 0.
            tasks = [(initial,i,w+scale*(delta+sign*(.32+.66*f)*e),sign,case)
                     for e,case in zip(eps,cases) for sign in (1,-1)]
            rows = list(pool.map(rollout,tasks))
            logs.extend(rows)
            diff = np.array([a['reward']-b['reward'] for a,b in zip(rows[::2],rows[1::2])])
            g = (np.tanh(diff/4.)[:,None]*eps).mean(0)
            if not np.isfinite(g).all():
                raise FloatingPointError('Nonfinite gradient')
            m,s = .76*m+.24*g,.98*s+.02*g*g
            delta = np.clip(.99*delta+(.046+.125*f)*(m/(1.-.76**i))/
                            (np.sqrt(s/(1.-.98**i))+1.e-8),-2.5,2.5)
            if i%10==0 or i==updates:
                p = root/f'policy-{i:03}.npz'
                save(p,w+scale*delta)
                checks.append(p)
            if i%4==0 or i==updates:
                write_csv(root/'training.csv',logs)
                print('update',i,'last96 active/hit',sum(r['active'] for r in logs[-96:]),
                      sum(r['hit'] for r in logs[-96:]),round(time.monotonic()-start,1),flush=True)
        elapsed = time.monotonic()-start
        dev = list(development())
        for p in checks:
            rs = list(pool.map(rollout,[(p,p.stem,None,0,case) for case in dev]))
            ranks[p.stem] = rank(rs)
            devlogs.extend(rs)
            write_csv(root/'development.csv',devlogs)
            print(p.stem,ranks[p.stem],flush=True)
    best = min(checks,key=lambda p:ranks[p.stem])
    result = dict(seed=SEED,development_seed=SEED+1,jobs=jobs,training_s=round(elapsed,2),
                  updates=updates,episodes=len(logs),parameters=SIZE,dev_cases=len(dev),ranks=ranks,
                  selected=best.stem,sha256=digest(best),baseline_sha256=digest(BASELINE))
    (root/'selection.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('selected',best.stem,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--updates',type=int,default=40)
    args = p.parse_args()
    train(args.out,args.jobs,args.updates)
