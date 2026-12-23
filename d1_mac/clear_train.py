"""Matched-exploration PPO for D435 per-edge timing and amplitude residuals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import time

import numpy as np

from .clear_policy import ACTIONS, BOUNDS, JointLift, SCHEMA, SHAPE_W
from .d435_run import digest
from .mixed import episode, START, DT
from .mixed_eval import write_csv
from .random_select import scene
from .timing import TimingDriver
from .timing_train import stair_case

BASE = Path(__file__).parent/'results/height/timing.npz'
SEED = 94701


def unit(value):
    return min(1., max(0., value))


def edge_reward(step):
    """The lower wheel sets clearance. Require both wheels to actually support load."""
    def axle(side):
        c = step[side+'_edge_mm']
        support = unit(step[side+'_support_ms']/120.)
        active = step[side+'_active']
        clearance = unit((c+6.)/8.) if c is not None and active else 0.
        return clearance, support, active
    rear, rs, ra = axle('rear')
    front, fs, fa = axle('front')
    lift = ra*unit(step['rear_pre_mm']/step['rise_mm'])
    air = unit(step['rear_command_air_ms']/60.)
    return (1.5*rear + .25*front + .6*rs + .4*fs + .4*(ra+fa)
            + .14*lift + .16*air)


def outcome(row, steps):
    pitch = max(0., row['max_pitch_deg']-10.)/5.
    roll = row['max_roll_deg']/5.
    attitude = .8*min(4., pitch*pitch) + .4*min(4., roll*roll)
    support = min(unit(s['rear_support_ms']/60.) for s in steps)
    return (2.*row['steps_passed']/len(steps) + 1.5*row['park_pass']
            + 3.5*row['active_pass'] + .6*support - attitude - 8.*(1-row['clean']))


def align(positions, steps):
    """Use world position only for offline reward attribution, never in observation."""
    matches = []
    for x in positions:
        near = [i for i, s in enumerate(steps) if abs(x-s['edge_m']) < .10]
        if len(near) != 1 or near[0] in matches:
            return None
        matches.append(near[0])
    return matches


def hard_pool():
    """Worst 20% of prior fast approaches, ranked by the lower middle-step margin."""
    rows = {}
    with (BASE.parent/'risers.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            if row['mode']=='after' and row['split']=='fast' and row['step'] in ('2','3'):
                k = int(row['case'])
                rows.setdefault(k, [float(row['speed']), float(row['distance_m']), int(row['seed']), []])
                rows[k][-1].append(float(row['rear_edge_mm']))
    ranked = sorted(rows, key=lambda i:min(rows[i][-1]))
    return [(k, *rows[k][:3]) for k in ranked[:len(ranked)//5]]


def sample(rng, index, hard):
    # Five pairs per block: three fresh fast, one difficult fast, one lower speed.
    source = 0
    if index%5 == 3:
        source, v, dist, seed = hard[rng.integers(len(hard))]
        v = float(rng.uniform(max(.75,v-.008), min(.80,v+.008)))
        x = 2.-float(rng.uniform(max(1.65,dist-.055), min(2.35,dist+.055)))
    else:
        v, x = stair_case(rng, (.45,.75) if index%5 == 4 else (.75,.8))
        seed = int(rng.integers(41,44))
    return int(rng.integers(1,2**31)), v, x, seed, source


def rollout(task):
    (key, speed, x, seed, source), policy, std, sign = task
    driver = TimingDriver(seed, BASE, d435=True)
    rng = np.random.default_rng(key)
    records, positions = [], []
    def decide(obs, distance):
        mu = policy@obs
        action = mu+sign*std*rng.standard_normal(len(ACTIONS))
        records.append((obs, action, mu, distance))
        return action
    def observe(body_x):
        for record in records[len(positions):]:
            positions.append(body_x+record[3])
    driver.lift = JointLift(driver.lift.actor, driver.lift.policy, decide)
    row, steps, _ = episode(scene(0.), driver, speed, START+round(5./speed/DT), x,
                            observe_plan=observe)
    ids = align(positions, steps)
    score = outcome(row, steps)
    local = [edge_reward(s) for s in steps]
    score += .35*np.mean(local)+.25*min(local)
    trajectory = []
    for j, (obs, act, mu, _) in enumerate(records):
        credit = 0.
        if ids is not None:
            i = ids[j]
            credit = local[i]+(.35*local[i+1] if i+1 < len(local) else 0.)
        trajectory.append((obs, act, mu, score+credit))
    stats = dict(key=key, sign=sign, speed=speed, distance_m=2.-x, seed=seed, hard_source=source,
                 parked=row['park_pass'], active=row['active_pass'], pitch=row['max_pitch_deg'],
                 roll=row['max_roll_deg'], decisions=len(records), matched=int(ids is not None),
                 reward=float(score))
    for i in (2,3):
        for field in ('edge_mm','support_ms','pre_mm','command_air_ms'):
            stats[f'rear{i}_{field}'] = steps[i-1]['rear_'+field]
    return trajectory, stats


def save(path, policy):
    with np.load(BASE,allow_pickle=False) as f:
        data = dict(f)
    np.savez(path, **(data | dict(schema=SCHEMA, residual=policy)))


def update_actor(torch, actor, opt, results, std):
    # Center each pair on the common approach; the two rollouts explore in
    # opposite directions. Do not align a missing or ambiguous decision by index.
    data = []
    for k in range(0,len(results),2):
        (a,r), (b,s) = results[k:k+2]
        if len(a)!=4 or len(b)!=4 or not (r['matched'] and s['matched']):
            continue
        for left,right in zip(a,b):
            diff = .5*(left[-1]-right[-1])
            data.extend([(*left[:3], diff), (*right[:3], -diff)])
    if not data:
        raise ValueError('No unambiguous matched trajectories')
    x, u, m, advantage = [torch.from_numpy(np.stack(c)) for c in zip(*data)]
    advantage = advantage/(advantage.std()+1e-8)
    for epoch in range(6):
        mean = actor(x)
        kl = (m-mean).square().sum(1).mean()/(2.*std**2)
        if kl.item()>.028:
            break
        log_ratio = ((u-m).square()-(u-mean).square()).sum(1)/(2.*std**2)
        ratio = log_ratio.exp()
        loss = -torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite PPO surrogate')
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(),.7)
        opt.step()
    return len(data)


def train(out, jobs, updates, pairs):
    if updates < 1 or pairs < 5 or pairs%5 or jobs < 1:
        raise ValueError('Expected positive jobs and updates, pairs in multiples of 5')
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    out.mkdir(parents=True, exist_ok=False)
    actor = torch.nn.Linear(SHAPE_W[1], SHAPE_W[0], bias=False, dtype=torch.float64)
    torch.nn.init.zeros_(actor.weight)
    opt = torch.optim.Adam(actor.parameters(), lr=.006)
    def export():
        return actor.weight.detach().numpy().copy()
    save(out/'initial.npz', export())
    hard = hard_pool()
    t = time.monotonic()
    samples, learning = [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for step in range(1,updates+1):
            u = (step-1)/max(updates-1,1)
            std = .045+.115*(1-u)
            opt.param_groups[0]['lr'] = .001+.005*(1-u)
            policy = export()
            cases = [sample(rng, i, hard) for i in range(pairs)]
            jobspec = [(case,policy,std,sign) for case in cases for sign in (1,-1)]
            results = list(pool.map(rollout, jobspec))
            used = update_actor(torch, actor, opt, results, std)
            batch = [dict(update=step, **r) for _,r in results]
            samples.extend(batch)
            fast = [r for r in batch if r['speed']>=.75]
            log = dict(update=step, decisions=used, std=std, lr=opt.param_groups[0]['lr'],
                       active=sum(r['active'] for r in batch), parked=sum(r['parked'] for r in batch),
                       score=float(np.mean([r['reward'] for r in batch])))
            for i in (2,3):
                key = f'rear{i}_edge_mm'
                vals = [r[key] for r in fast if r[key] is not None]
                log[key] = float(np.median(vals)) if vals else None
            learning.append(log)
            if step%6 == 0 or step==updates:
                save(out/f'policy-{step:03}.npz', export())
                print(round(time.monotonic()-t,1), log, flush=True)
    write_csv(out/'sampled.csv', samples)
    write_csv(out/'learning.csv', learning)
    cfg = dict(seed=SEED, jobs=jobs, updates=updates, pairs=pairs, episodes=len(samples),
               decisions=sum(r['decisions'] for r in learning), fast=sum(r['speed']>=.75 for r in samples),
               base_sha256=digest(BASE), hard_source_sha256=digest(BASE.parent/'risers.csv'),
               actions=ACTIONS, bounds=BOUNDS.tolist(), seconds=round(time.monotonic()-t,2))
    (out/'training.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(cfg)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--updates', type=int, default=48)
    p.add_argument('--pairs', type=int, default=15)
    args = p.parse_args()
    train(args.out, args.jobs, args.updates, args.pairs)
