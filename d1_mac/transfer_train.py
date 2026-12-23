"""Paired whole-episode learning for tread handover and high-speed rear clearance."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .d435_run import digest
from .drive_train import DriveAudit, motion, score
from .mixed_eval import write_csv
from .robust_audit import get_case
from .robust_env import run_episode
from .split_audit import vertical_force
from .transfer_policy import BASELINE, SIZE, save

SEED, PAIRS = 261701, 10


class HandoverAudit(DriveAudit):
    """Count only established tread contacts. No controller reads this array."""
    def __init__(self,p,edges,brake):
        super().__init__(p,edges,brake)
        self.support = np.zeros(((brake+60)*10,2))

    def tread_contact(self,ms,c,wheel,j):
        self.support[ms//2,j//2] += max(0.,vertical_force(c,self.force,wheel))

    def metrics(self,p,term):
        return super().metrics(p,term) | dict(tread=self.support[:self.count])


def exchange(tread,step):
    issue = step['rear_flex_ms']
    if issue is None or (issue+200)//2>len(tread):
        return None,None,None
    window = tread[(issue+20)//2:(issue+200)//2]
    return (int(2*np.sum(window.sum(1)==0.)),*map(float,window.sum(0)*.002))


def parameters():
    w = np.zeros(SIZE)
    # Pilot sweeps of measured spacing/rise and isolated phase coefficients.
    w[[0,2,6,7]] = .26,-.48,-.07,-.54
    w[[20,22,26,27]] = .12,-.14,-.12,-.34
    w[48:] = .015,-.002,-.003,0.
    scale = np.r_[np.tile(np.repeat([.115,.11,.15,.13],5),2),
                  np.full(8,.16),.0025,.002,.0012,.0014]
    return w,scale


def spec(m,group,*,dv=0.,dx=0.,imu=None):
    return (group,m['scenario'],m['seed'],m['speed']+dv,m['start']+dx,
            m['noise_seed'],m['noise_seed'] if imu is None else imu)


def sample(rng,i):
    for k,mode in enumerate(('terrain','combined')):
        a = get_case(mode,6082)
        yield spec(a,'near',dv=rng.uniform(-.013,.013),dx=rng.uniform(-.028,.028),
                   imu=int(rng.integers(10**7,10**9)))
    for j,(lo,hi) in enumerate(((.45,.55),(.45,.55),(.56,.66),(.55,.75),(.45,.72),(.75,.80),(.75,.80),(.75,.80))):
        mode = ('terrain','combined','depth','sensor','terrain','clean','combined','depth')[j]
        if j in (1,2,3,4,7):
            mode = ('depth','terrain','combined','sensor')[(j+i)%4]
        v,x = rng.uniform(lo,hi),rng.uniform(-.35,.35)
        seed = int(rng.integers(10**7,10**9))
        yield 'random',mode,41+(j+i)%3,v,x,seed,seed


def development():
    rng = np.random.default_rng(SEED+1)
    for mode in ('terrain','combined','clean'):
        yield spec(get_case(mode,6082),'original')
    for mode in ('terrain','combined'):
        for _ in range(10):
            yield spec(get_case(mode,6082),'near',dv=rng.uniform(-.01,.01),dx=rng.uniform(-.023,.023),
                       imu=int(rng.integers(10**7,10**9)))
    for i in range(84):
        mode = ('clean','sensor','depth','terrain','combined','clean','combined')[i//12]
        lo,hi = ((.75,.80) if i//12==5 else ((.45,.55),(.55,.75),(.75,.8),(.605,.62))[i%4])
        j = int(rng.integers(10**7,10**9))
        yield 'dev',mode,41+i%3,rng.uniform(lo,hi),rng.uniform(-.35,.35),j,j


def rollout(task):
    path,name,w,sign,s = task
    group,scenario,seed,v,x,j,sensor = s
    row,steps,_ = run_episode(path,seed,v,x,scenario=scenario,noise_seed=j,sensor_seed=sensor,
                        configure=(lambda d:d.lift.set_weight(w)) if w is not None else None,
                        audit_type=HandoverAudit)
    r = motion(row,steps,row['xs'])
    extra = {}
    reward = score(r,steps,v)
    for n,step in enumerate(steps[:3],1):
        gap,front,rear = exchange(row['tread'],step)
        extra.update({f'gap{n}_ms':gap,f'front{n}_ns':front,f'rear{n}_ns':rear})
        if gap is not None:
            reward -= .023*max(0.,gap-40.)+.04*max(0.,15.-front)
            reward += 1.7*min(1.,(r[f'dx{n}'] or 0.)/(180.*v))
    # A stalled wheel lacks a crossing timestamp but may push on the wall
    # until termination. Use the accumulated exposure even on incomplete runs.
    extra['rear2_observed_ms'] = steps[1]['rear_precontact_ms']
    reward -= .3*max(0.,-r['jx3'])+.03*extra['rear2_observed_ms']
    if r['active'] and r['actual'] is not None:
        reward -= .45*r['rear']+.10*r['front']+1.6*max(0.,abs(r['bias'])-1.8)
        fast = max(0.,min(1.,(v-.67)/.08))
        for k,z in ((2,26.),(3,20.)):
            reward -= (.24+.53*fast)*max(0.,4.+fast*(z-4.)-r[f'edge{k}'])
        reward -= .26*max(0.,3.-steps[2]['front_edge_mm'])
    else:
        reward -= 75.
    return dict(name=name,sign=sign,group=group,scenario=scenario,seed=seed,speed=v,x=x,
                noise_seed=j,sensor_seed=sensor,reward=reward,**extra,**r)


def rank(rows):
    original = [r for r in rows if r['group']=='original']
    near = [r for r in rows if r['group']=='near']
    dev = [r for r in rows if r['group']=='dev']
    clean = [r for r in dev if r['scenario'] in ('clean','sensor')]
    fast = [r for r in dev if r['scenario']=='clean' and r['speed']>=.75 and r['hit']]
    miss = lambda rs:sum(not r['hit'] for r in rs)
    margins = [float(np.mean([r[f'edge{k}'] for r in fast])) if fast else -100. for k in (2,3)]
    deficit = max(0.,25.-margins[0])+max(0.,19.-margins[1])
    def cost(r):
        if not r['hit']:
            return 100.
        return (r['rear']+.14*r['front']+3.*abs(r['bias'])+25.*r['std']+
                .40*r['pitch']+.025*r['gap2_ms']+.12*max(0.,-r['jx3']))
    return [miss(original),miss(clean),miss(near),miss(dev)+int(deficit>1.),
            float(np.mean([cost(r) for r in rows]))+deficit+
            .14*sum(not r['hit'] or abs(r['bias'])>5. for r in rows)]


def train(root,jobs,updates=36):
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
            tasks = [(initial,i,w+scale*(delta+sign*(.38+.66*f)*e),sign,specimen)
                     for e,specimen in zip(eps,sample(rng,i),strict=True) for sign in (1,-1)]
            rows = list(pool.map(rollout,tasks))
            logs.extend(rows)
            diff = np.array([a['reward']-b['reward'] for a,b in zip(rows[::2],rows[1::2])])
            g = (np.tanh(diff/6.)[:,None]*eps).mean(0)
            if not np.isfinite(g).all():
                raise FloatingPointError('Nonfinite gradient')
            m,s = .76*m+.24*g,.98*s+.02*g*g
            delta = np.clip(.99*delta+(.065+.175*f)*(m/(1.-.76**i))/
                            (np.sqrt(s/(1.-.98**i))+1.e-8),-3.,3.)
            if i%9==0 or i==updates:
                p = root/f'policy-{i:03}.npz'
                save(p,w+scale*delta)
                checks.append(p)
            if i%3==0 or i==updates:
                write_csv(root/'training.csv',logs)
                print('update',i,'last60 active/hit',sum(r['active'] for r in logs[-60:]),
                      sum(r['hit'] for r in logs[-60:]),round(time.monotonic()-start,1),flush=True)
        elapsed = time.monotonic()-start
        dev = list(development())
        for p in checks:
            rs = list(pool.map(rollout,[(p,p.stem,None,0,case) for case in dev]))
            ranks[p.stem] = rank(rs)
            devlogs.extend(rs)
            write_csv(root/'development.csv',devlogs)
            print(p.stem,ranks[p.stem],flush=True)
    best = min(checks,key=lambda p:ranks[p.stem])
    target = root/'selected.npz'
    shutil.copyfile(best,target)
    result = dict(seed=SEED,development_seed=SEED+1,jobs=jobs,training_s=round(elapsed,2),
                  updates=updates,episodes=len(logs),parameters=SIZE,dev_cases=len(dev),ranks=ranks,
                  selected=best.stem,sha256=digest(target),baseline_sha256=digest(BASELINE))
    (root/'selection.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('selected',best.stem,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--updates',type=int,default=36)
    args = p.parse_args()
    train(args.out,args.jobs,args.updates)
