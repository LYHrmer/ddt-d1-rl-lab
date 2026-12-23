"""Episodic PPO with two continuous actions per camera-confirmed riser.

The actor runs in the simulator workers. Only the sampled latent actions, their
features and measured returns are handed back to the learner. No old trigger
distances, joint labels or preferred times are used in the objective.
"""
import argparse
import csv
import json
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .mixed import course, Driver, episode, START, DT
from task_a.tools.d1g2_taska_timing import TimedLift, FEATURES, SCHEMA, TimingPolicy

WORLDS = {}


def rollout(task):
    key,weight,bias,std,focus,d435 = task
    rng = np.random.default_rng(key)
    kind = 'stairs' if rng.random()<.77 else 'single'
    speed = float(rng.uniform(.445,.815))
    if focus and rng.random()<.65:
        speed = float(rng.uniform(.425,.55))
    # All starts and velocities are sampled, with no scored layout in the sampler.
    x = float(rng.uniform(.33,.70))
    base_seed = int(rng.integers(41,44))
    if (kind,d435) not in WORLDS:
        WORLDS[kind,d435] = course(kind,d435=d435)
    world = WORLDS[kind,d435]
    d = Driver(base_seed,d435=d435)
    records = []
    def sample(obs):
        mu = weight@obs+bias
        u = mu+std*rng.standard_normal(2)
        records.append((obs,u,mu))
        return u
    d.lift = TimedLift(d.lift.actor,sample)
    length = 3.70 if kind=='stairs' else 2.65
    row,detail,_ = episode(world,d,speed,START+round(length/speed/DT),start=x)
    # Whole-episode credit includes landing, not just initiation of swing.
    passed = row['steps_passed']/len(detail)
    good = row['steps_active']/len(detail)
    costs = max(0.,row['max_pitch_deg']-12.)*.025 + .4*(1-row['clean'])
    score = 2.*passed + 1.5*row['park_pass'] + good + .9*row['active_pass'] - costs
    # Edge-local shaping is only used if all edges were observed in order.
    trajectory = []
    for i,(obs,u,mu) in enumerate(records):
        bonus = 0.
        if len(records)==len(detail):
            r = detail[i]
            for side in ('front','rear'):
                bonus += .55*r[side+'_active']+.40*min(1.,r[side+'_pre_mm']/r['rise_mm'])
        trajectory.append((obs,u,mu,score+bonus))
    return trajectory,(int(kind=='stairs'),row['park_pass'],row['active_pass'],good,score)


def save(path,w,b):
    np.savez(path,schema=SCHEMA,weight=w,bias=b)


def train(out,jobs,seed,updates,batch,resume=None,*,d435=False):
    if updates<1 or batch<2 or jobs<1:
        raise ValueError('Expected positive updates and workers, batch size >=2')
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out.mkdir(exist_ok=False,parents=True)
    actor = torch.nn.Linear(FEATURES,2,dtype=torch.float64)
    torch.nn.init.zeros_(actor.weight)
    torch.nn.init.zeros_(actor.bias)
    if resume is not None:
        initial = TimingPolicy(resume)
        with torch.no_grad():
            actor.weight.copy_(torch.from_numpy(initial.weight))
            actor.bias.copy_(torch.from_numpy(initial.bias))
    opt = torch.optim.Adam(actor.parameters(),lr=.004)
    def export():
        return actor.weight.detach().numpy().copy(),actor.bias.detach().numpy().copy()
    save(out/'initial.npz',*export())
    start = time.monotonic()
    count = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool, (out/'learning.csv').open('w',newline='') as f:
        log = csv.writer(f,lineterminator='\n')
        log.writerow(['update','rollouts','decisions','std','stair_park','stair_active',
                      'single_park','single_active','avg_step_active','return'])
        for update in range(1,updates+1):
            progress = (update-1)/max(1,updates-1)
            std = .035+.30*(1-progress)**1.5
            opt.param_groups[0]['lr'] = .00035+.004*(1-progress)
            if resume is not None:
                std = .022+.055*(1-progress)
                opt.param_groups[0]['lr'] = .00015+.00085*(1-progress)
            w,b = export()
            keys = rng.integers(1,2**31,size=batch)
            results = list(pool.map(rollout,[(k,w,b,std,resume is not None,d435) for k in keys]))
            data = [x for trajectory,_ in results for x in trajectory]
            obs,actions,old_mu,returns = [np.stack(x) for x in zip(*data)]
            count += len(data)
            # Ridge baseline for the on-policy episodic returns. Each decision
            # sees the terminal return and its own local clearance bonus.
            X = np.column_stack((obs,np.ones(len(obs))))
            coef = np.linalg.solve(X.T@X+.15*np.eye(X.shape[1]),X.T@returns)
            # Accelerate can raise spurious FP flags on this small GEMV.
            # Check every result against an independent row reduction.
            with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
                baseline = X@coef
            if not np.isfinite(baseline).all() or not np.allclose(
                    baseline,(X*coef).sum(axis=1),rtol=1.e-10,atol=1.e-10):
                raise FloatingPointError('Invalid fitted return baseline')
            advantages = returns-baseline
            adv = torch.from_numpy((advantages-advantages.mean())/(advantages.std()+1.e-8))
            x,u,m = [torch.from_numpy(a) for a in (obs,actions,old_mu)]
            for epoch in range(6):
                mean = actor(x)
                log_ratio = ((u-m).square()-(u-mean).square()).sum(1)/(2.*std**2)
                ratio = log_ratio.exp()
                loss = -torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
                if ((m-mean).square().sum(1).mean()/(2*std**2)).item()>.025:
                    break
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite PPO surrogate')
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(),.7)
                opt.step()
            vals = np.array([r for _,r in results])
            rates = [float(vals[vals[:,0]==k,j].mean()) if np.any(vals[:,0]==k) else ''
                     for k in (1,0) for j in (1,2)]
            log.writerow([update,update*batch,count,std,*rates,*vals[:,3:].mean(0)])
            f.flush()
            if update%5==0 or update==updates:
                save(out/f'policy-{update:03}.npz',*export())
                print(update,round(time.monotonic()-start,1),rates,
                      np.round(np.column_stack(export()),3).tolist(),flush=True)
    save(out/'timing.npz',*export())
    stats = dict(seed=seed,updates=updates,batch=batch,episodes=batch*updates,decisions=count,
                 seconds=round(time.monotonic()-start,2),workers=jobs,device='cpu')
    if d435:
        stats['camera'] = 'D435 640x480 Z16'
    if resume is not None:
        stats['slow_finetune_from'] = resume.name
    (out/'training.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--seed',type=int,default=74)
    parser.add_argument('--updates',type=int,default=70)
    parser.add_argument('--batch',type=int,default=40)
    parser.add_argument('--jobs',type=int,default=6)
    parser.add_argument('--slow-from',type=Path,help='Warm start a low-speed follow-up from an exported timing actor')
    parser.add_argument('--d435',action='store_true',help='Use the D435 payload and depth profile')
    a = parser.parse_args()
    train(a.out,a.jobs,a.seed,a.updates,a.batch,a.slow_from,d435=a.d435)
