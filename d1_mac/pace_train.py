"""Policy gradients with mirrored parameter exploration and difficult-state branching."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import mujoco as mj

from .pace_policy import BOUNDS, FEATURES, SHAPE, SCHEMA, PaceLift
from .pace_run import BASE, PaceAudit, START, DT, TimingDriver, scene
from .mixed import Plant, Sensors
from .mixed_eval import write_csv
from .timing_train import stair_case
from .d435_run import digest

SEED = 119510
AXLES = ('front', 'rear')


def kernel(x, scale):
    return math.exp(-.5*(x/scale)**2)


def quality(step, axle):
    """Task-space terms are indexed by measured contacts, never the plan index."""
    margin = step[axle+'_margin_mm']
    if not step['crossed'] or margin is None or not step[axle+'_active']:
        return 0.
    return (kernel(max(0., 2.-margin), 14.) + kernel(step[axle+'_impulse_ns'], 45.)
            + .35*min(1.,step[axle+'_support_ms']/70.))


def score(row, steps, cmd, refine=False):
    # Avoid rewarding a skip, missed edge, stall or unfinished velocity window.
    total = (4.*row['park_pass'] + 5.*row['active_pass'] + row['steps_active']
             - 10.*(1-row['clean']))
    quality_by_axle = [quality(s,a) for s in steps for a in AXLES]
    total += .6*sum(quality_by_axle) + min(quality_by_axle)
    if row['traverse_s'] is not None:
        total += (2.*kernel(row['traverse_mps']-cmd, .089)
                  + 1.5*kernel(row['stair_mps']-cmd, .12)
                  + 3.*kernel(row['traverse_rmse_mps'], .21)
                  + kernel(max(0.,cmd*.55-row['traverse_min_mps']), .24))
    if refine and row['traverse_s'] is not None:
        # Once support is reliable, narrow the admissible tracking error and
        # make small pre-crossing impulses distinguishable on *both* axles.
        total += 2.5*kernel(row['traverse_mps']-cmd, .046)
        total += 1.5*kernel(row['stair_mps']-cmd, .064)
        total += sum(.55*kernel(s[a+'_impulse_ns'], 17.)*s[a+'_active']
                     for s in steps for a in AXLES)
        weakest = min(s[a+'_command_air_ms'] for s in steps for a in AXLES)
        total += 1.5*min(1.,weakest/50.)
    return (total + kernel(max(0.,row['max_pitch_deg']-10.), 3.)
            + kernel(row['max_roll_deg'], 3.))


def initiate(speed, x, seed, weight):
    world = scene(0.)
    p = Plant(world.model)
    p.reset(x)
    driver = TimingDriver(seed, BASE, d435=True)
    driver.lift = PaceLift(driver.lift, weight)
    audit = PaceAudit(p,world.edges,START+round(5./speed/DT))
    audit.command = speed
    audit.start_x = x
    return p, driver, Sensors(audit, True)


def fork(state):
    # Copy FIFO, motor & IMU state, delayed depth, edge map, policy history and
    # previous-step support together. Only the read-only model is shared.
    p = state[0]
    return copy.deepcopy(state, {id(p.m):p.m, id(p.d):copy.copy(p.d)})


def advance(state, until):
    p, driver, sensor = state
    audit = sensor.audit
    while p.tick < until:
        cmd = audit.command if START<=p.tick<audit.brake_tick else 0.
        depth, _ = sensor.depth(p)
        wheel, delta, _ = driver.step(p.tick, p.base_obs(cmd), sensor.speed,
                                      -p.d.xmat[p.b].reshape(3,3)[2], depth, p.base_action(cmd,0.))
        if p.advance(wheel, delta, sensor) or abs(p.pitch()) > math.radians(25):
            return True
        # End training outside a broad progress corridor. No such shortcut in evaluation.
        if p.tick>START+60 and cmd and p.d.qpos[0]<3.15:
            if p.tick*DT > .2+(3.15-audit.start_x)/cmd+1.:
                return True
    return False


def finish(state, weight, stopped=False, refine=False, *, objective=score):
    p, driver, sensor = state
    audit = sensor.audit
    driver.lift.weight = weight
    early = stopped or advance(state, audit.brake_tick+60)
    row = audit.metrics(p,early)
    steps = audit.detail
    impulse = [sum(s[a+'_impulse_ns'] for s in steps) for a in AXLES]
    # A hard state includes *when* a failure or large error occurred.
    ranked = [(2.35-quality(s,a)+2.*(1-s[a+'_active']), s['step'], a,
               s[a+'_first_ms'] or s[a+'_edge_ms'] or p.tick*20) for s in steps for a in AXLES]
    loss, level, axle, at = max(ranked)
    return dict(reward=objective(row, steps, audit.command, refine), active=row['active_pass'],
                parked=row['park_pass'], early=int(early), level=level, axle=axle, at_ms=at,
                difficulty=loss, pitch=row['max_pitch_deg'], front_ns=impulse[0], rear_ns=impulse[1],
                speed_mps=row['traverse_mps'], rmse=row['traverse_rmse_mps'])


def paired(spec):
    args, policy, noise, refine = spec
    speed, x, seed, tick, dv, source = args
    state = initiate(speed,x,seed,policy)
    p, driver, sensor = state
    early = advance(state,tick)
    if dv and not early:
        # A physical velocity perturbation, also registered by the ideal IMU.
        p.d.qvel[0] += dv
        sensor.speed += dv
        mj.mj_forward(p.m,p.d)
    start = dict(speed=speed, distance_m=2.-x, seed=seed, fork_tick=p.tick, dv=dv, source=source)
    return [dict(**start, sign=sign, **finish(branch, policy+sign*noise, early, refine))
            for sign, branch in ((1, fork(state)),(-1,state))]


def sample(rng, idx, hard, refine=False):
    if idx%4==3 and hard:
        old = hard[int(rng.integers(len(hard)))]
        # Reconstruct the prefix with the current mean policy; randomize the
        # branch point as well as the impulse, leaving the camera history intact.
        tick = max(START,old['at_ms']//20-int(rng.integers(7,17)))
        return (old['speed'], 2.-old['distance_m'], old['seed'], tick,
                float(rng.uniform(-.055,.055)), old['episode'])
    bands = ((.75,.80),(.53,.75),(.45,.53)) if refine else ((.75,.80),(.75,.80),(.45,.75))
    v,x = stair_case(rng,bands[idx%4] if idx%4!=3 else bands[0])
    return v, x, int(rng.integers(41,44)), 0, 0., 0


def save(path, policy):
    with np.load(BASE,allow_pickle=False) as f:
        np.savez(path, **(dict(f)|dict(schema=SCHEMA,pace=policy)))


def train(out, jobs, updates, pairs, resume=None):
    if updates < 1 or pairs < 4 or pairs%4 or jobs < 1:
        raise ValueError('Positive jobs and updates, pairs in multiples of 4')
    refine = resume is not None
    seed = SEED + int(refine)
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=False)
    policy, m, v = np.zeros((3,*SHAPE))
    if refine:
        with np.load(resume,allow_pickle=False) as data:
            if data['schema'].item()!=SCHEMA:
                raise ValueError('Invalid pace checkpoint')
            policy[:] = data['pace']
    save(out/'initial.npz', policy)
    history, learning, queue = [], [], deque(maxlen=12*pairs)
    t = time.monotonic()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for step in range(1,updates+1):
            f = 1.-(step-1)/max(1,updates-1)
            std, lr = .012+.050*f, .003+.020*f
            if refine:
                std, lr = .006+.024*f, .0016+.009*f
            hard = sorted(queue,key=lambda r:r['difficulty'],reverse=True)[:len(queue)//4]
            eps = rng.standard_normal((pairs,*SHAPE))
            specs = [(sample(rng,i,hard,refine),policy,std*eps[i],refine) for i in range(pairs)]
            results = list(pool.map(paired,specs))
            # Smoothed mirrored return difference: robust to rare large failure costs.
            diff = np.array([a['reward']-b['reward'] for a,b in results])
            grad = np.einsum('i,ijk->jk',np.tanh(diff/1.5),eps)/pairs
            m = .85*m+.15*grad
            v = .98*v+.02*grad*grad
            policy += lr*(m/(1-.85**step))/(np.sqrt(v/(1-.98**step))+1.e-8)
            batch = []
            for pair in results:
                for r in pair:
                    row = dict(update=step, episode=len(history)+1, **r)
                    history.append(row)
                    batch.append(row)
                    if not r['source'] and not r['early']:
                        queue.append(row)
            log = dict(update=step, std=std, lr=lr, active=sum(r['active'] for r in batch),
                       parked=sum(r['parked'] for r in batch), early=sum(r['early'] for r in batch))
            for key in ('reward','front_ns','rear_ns','speed_mps','rmse'):
                values = [r[key] for r in batch if r[key] is not None]
                log[key] = round(float(np.mean(values)),4) if values else None
            learning.append(log)
            if step%8 == 0 or step==updates:
                save(out/f'policy-{step:03}.npz', policy)
                print(round(time.monotonic()-t,1),log,flush=True)
    write_csv(out/'sampled.csv',history)
    write_csv(out/'learning.csv',learning)
    cfg = dict(seed=seed,jobs=jobs,updates=updates,pairs=pairs,episodes=len(history),
               branched=sum(bool(r['source']) for r in history),early=sum(r['early'] for r in history),
               fast=sum(r['speed']>=.75 for r in history),base_sha256=digest(BASE),
               features=FEATURES,bounds=BOUNDS.tolist(),seconds=round(time.monotonic()-t,2))
    if refine:
        cfg['resume_sha256'] = digest(resume)
    (out/'training.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(cfg)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--updates', type=int, default=80)
    parser.add_argument('--pairs', type=int, default=16)
    parser.add_argument('--resume',type=Path,help='Start a precision stage from a pace checkpoint')
    args = parser.parse_args()
    train(args.out,args.jobs,args.updates,args.pairs,args.resume)
