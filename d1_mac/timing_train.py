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
BASE_HEIGHT_WEIGHT = .4
FAST_HEIGHT_WEIGHT = 1.2


def rear_height_bonus(speed, step, active_pass):
    """Extra training credit only for successful fast flights."""
    if speed < .75 or step['step'] not in (2, 3) or not active_pass:
        return 0.
    return (FAST_HEIGHT_WEIGHT - BASE_HEIGHT_WEIGHT) * min(1., step['rear_pre_mm']/step['rise_mm'])


def stair_case(rng, speed_range=(.45, .80)):
    """Sample the approach in body coordinates. The first riser is at x=2 m."""
    distance = float(rng.uniform(1.65, 2.35))
    speed = float(rng.uniform(*speed_range))
    return speed, 2.-distance


def speed_ranges(batch, fast):
    """Use three fast approaches for every two lower-speed ones in a fast batch."""
    if not fast:
        return [(.45,.80)]*batch
    if batch%5:
        raise ValueError('Fast batches must be divisible by five')
    return ([(.75,.80)]*3 + [(.45,.75)]*2)*(batch//5)


def margins(detail):
    """Score the weaker axle at each edge. Reward headroom over the audit thresholds."""
    def axle(r, side):
        flight = min(1., r[side+'_command_air_ms']/50.)
        height = min(1., r[side+'_pre_mm']/30.)
        return .5*flight + .5*height
    return [min(axle(r,'front'), axle(r,'rear')) for r in detail]


def rollout(task):
    key,weight,bias,std,focus,d435,randomized,speeds,gains,height = task
    rng = np.random.default_rng(key)
    if randomized:
        kind = 'stairs'
        speed, x = stair_case(rng,speeds)
    else:
        kind = 'stairs' if rng.random()<.77 else 'single'
        speed = float(rng.uniform(.445,.815))
        if focus and rng.random()<.65:
            speed = float(rng.uniform(.425,.55))
        x = float(rng.uniform(.33,.70))
    base_seed = int(rng.integers(41,44))
    if (kind,d435) not in WORLDS:
        WORLDS[kind,d435] = course(kind,d435=d435)
    world = WORLDS[kind,d435]
    d = Driver(base_seed,d435=d435)
    if gains:
        from .timing import scaled_actor
        d.lift.actor = scaled_actor(d.lift.actor, gains['rear_calf_gain'], gains['rear_calf_slope'],
                                    gains.get('rear_calf_low_slope'))
    records = []
    def sample(obs):
        mu = weight@obs+bias
        u = mu+std*rng.standard_normal(2)
        records.append((obs,u,mu))
        return u
    d.lift = TimedLift(d.lift.actor,sample)
    length = 5. if randomized else (3.70 if kind=='stairs' else 2.65)
    row,detail,_ = episode(world,d,speed,START+round(length/speed/DT),start=x)
    # Whole-episode credit includes landing, not just initiation of swing.
    passed = row['steps_passed']/len(detail)
    good = row['steps_active']/len(detail)
    costs = max(0.,row['max_pitch_deg']-12.)*.025 + .4*(1-row['clean'])
    score = 2.*passed + 1.5*row['park_pass'] + good + .9*row['active_pass'] - costs
    if randomized:
        reserve = margins(detail)
        score += .8*min(reserve) + .4*row['active_pass']
    # Edge-local shaping is only used if all edges were observed in order.
    trajectory = []
    extra = [0.]*len(detail)
    for i,(obs,u,mu) in enumerate(records):
        bonus = 0.
        if len(records)==len(detail):
            r = detail[i]
            for side in ('front','rear'):
                bonus += .55*r[side+'_active']+BASE_HEIGHT_WEIGHT*min(1.,r[side+'_pre_mm']/r['rise_mm'])
            if randomized:
                bonus += 1.5*reserve[i]
            if height:
                extra[i] = rear_height_bonus(speed, r, row['active_pass'])
                bonus += extra[i]
        trajectory.append((obs,u,mu,score+bonus))
    approach = (speed, x, base_seed)
    if height:
        approach += tuple(detail[i]['rear_pre_mm'] for i in (1, 2)) + (extra[1], extra[2])
    return trajectory, (int(kind=='stairs'),row['park_pass'],row['active_pass'],good,score), approach


def save(path,w,b,**gains):
    np.savez(path,schema=SCHEMA,weight=w,bias=b,**gains)


def train(out,jobs,seed,updates,batch,resume=None,*,d435=False,randomized=False,fast=False,height=False):
    if updates<1 or batch<2 or jobs<1:
        raise ValueError('Expected positive updates and workers, batch size >=2')
    if height:
        fast = True
    if fast:
        d435 = randomized = True
    if randomized and (not d435 or resume is None):
        raise ValueError('Random stairs require a D435 warm start')
    ranges = speed_ranges(batch,fast)
    gains = {}
    if fast:
        # Keep the previous P1 amplitude correction during exploration AND replay.
        with np.load(resume, allow_pickle=False) as src:
            gains = {k:src[k].item() for k in ('rear_calf_gain','rear_calf_slope')}
            if 'rear_calf_low_slope' in src:
                gains['rear_calf_low_slope'] = src['rear_calf_low_slope'].item()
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
    save(out/'initial.npz',*export(),**gains)
    start = time.monotonic()
    count = 0
    sampled = []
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
            if fast:
                std = .009+.021*(1-progress)
                opt.param_groups[0]['lr'] = .00006+.00029*(1-progress)
            w,b = export()
            keys = rng.integers(1,2**31,size=batch)
            tasks = [(k,w,b,std,resume is not None,d435,randomized,speeds,gains,height)
                     for k,speeds in zip(keys,ranges)]
            results = list(pool.map(rollout,tasks))
            data = [x for trajectory,_,_ in results for x in trajectory]
            if randomized:
                for key,(_,metrics,(speed,x,base_seed,*lift)) in zip(keys,results):
                    sampled.append((update,key,speed,2.-x,base_seed,*metrics[1:3],*lift))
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
            vals = np.array([r for _,r,_ in results])
            rates = [float(vals[vals[:,0]==k,j].mean()) if np.any(vals[:,0]==k) else ''
                     for k in (1,0) for j in (1,2)]
            log.writerow([update,update*batch,count,std,*rates,*vals[:,3:].mean(0)])
            f.flush()
            if update%5==0 or update==updates:
                save(out/f'policy-{update:03}.npz',*export(),**gains)
                print(update,round(time.monotonic()-start,1),rates,
                      np.round(np.column_stack(export()),3).tolist(),flush=True)
    save(out/'timing.npz',*export(),**gains)
    stats = dict(seed=seed,updates=updates,batch=batch,episodes=batch*updates,decisions=count,
                 seconds=round(time.monotonic()-start,2),workers=jobs,device='cpu')
    if d435:
        stats['camera'] = 'D435 640x480 Z16'
    if randomized:
        import hashlib
        stats.update(randomized_from_sha256=hashlib.sha256(resume.read_bytes()).hexdigest(),
                     distance_m=[1.65,2.35],speed_m_s=[.45,.8])
        if fast:
            stats.update(fast_min_m_s=.75, fast_episodes=sum(r[2]>=.75 for r in sampled),
                         frozen_gains=gains)
        columns = ['update','key','speed','distance_m','seed','park_pass','active_pass']
        if height:
            stats['height_reward'] = dict(base=BASE_HEIGHT_WEIGHT, fast_rear=FAST_HEIGHT_WEIGHT,
                                          steps=[2,3], cap='rise_mm', requires_active_pass=True)
            columns += ['rear2_pre_mm', 'rear3_pre_mm', 'rear2_bonus', 'rear3_bonus']
        with (out/'sampled.csv').open('w',newline='') as f:
            log = csv.writer(f,lineterminator='\n')
            log.writerow(columns)
            log.writerows(sampled)
    elif resume is not None:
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
    warm = parser.add_mutually_exclusive_group()
    warm.add_argument('--slow-from',type=Path,help='Warm start a low-speed follow-up from an exported timing actor')
    warm.add_argument('--random-from',type=Path,help='Fine-tune D435 timing on randomized four-riser approaches')
    warm.add_argument('--height-from',type=Path,help='Increase rear height rewards on fast risers two and three')
    warm.add_argument('--fast-from',type=Path,help='Fine-tune D435 timing with 60 percent fast approaches')
    parser.add_argument('--d435',action='store_true',help='Use the D435 payload and depth profile')
    a = parser.parse_args()
    train(a.out,a.jobs,a.seed,a.updates,a.batch,a.height_from or a.fast_from or a.random_from or a.slow_from,
          d435=a.d435 or bool(a.random_from),randomized=bool(a.random_from),fast=bool(a.fast_from),
          height=bool(a.height_from))
