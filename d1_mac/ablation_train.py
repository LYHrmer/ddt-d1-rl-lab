"""Matched short D1 retrains. Training streams and evaluation starts are disjoint."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from . import pace_train as pt
from .clear_train import outcome, edge_reward

SEEDS = (130401,130402,130403)
ARMS = ('full','no_feedback','no_residual','old_reward','no_hard','no_curriculum')
HEAD = {'no_feedback':'hold','no_residual':'direct'}
UPDATES, SWITCH, PAIRS = 24,16,8
CHECKS = (8,16,20,24)


def old_score(row, steps, cmd, refine):
    # Aggregate the previous per-plan credit for one parameter perturbation per run.
    local = [edge_reward(s) for s in steps]
    credit = np.mean(local)+.35*sum(local[1:])/len(local)
    return float(outcome(row,steps)+.35*np.mean(local)+.25*min(local)+credit)


def save(path, policy, arm):
    with np.load(pt.BASE, allow_pickle=False) as f:
        np.savez(path, **(dict(f)|dict(schema=pt.SCHEMA, pace=policy,
                                     head=HEAD.get(arm,'feedback'))))


def schedule(seed):
    # Permute the *same* mix of approaches and reward widths, keeping optimizer
    # resets, update budget and exploration stream fixed.
    rng = np.random.default_rng([seed,1])
    starts = [[pt.sample(rng,i,[],step>=SWITCH) for i in range(PAIRS)]
              for step in range(UPDATES)]
    order = np.random.default_rng([seed,2]).permutation(UPDATES)
    return starts,order


def train_pair(state, args, arm, policy, noise, fine):
    speed, x, seed, tick, dv, source = args
    p, driver, sensors = state
    driver.lift.head = HEAD.get(arm,'feedback')
    driver.lift.weight = policy
    early = pt.advance(state,tick) if source else False
    if dv and not early:
        p.d.qvel[0] += dv
        sensors.speed += dv
        mj.mj_forward(p.m,p.d)
    start = dict(speed=speed,start=x,distance_m=2.-x,seed=seed,source=source,tick=tick,dv=dv,precision=int(fine))
    objective = old_score if arm=='old_reward' else pt.score
    return [dict(**start,sign=sign,**pt.finish(branch,policy+sign*noise,early,fine,objective=objective))
            for sign,branch in ((1,pt.fork(state)),(-1,state))]


def worker(batch):
    # On ordinary starts every arm is identical before the first camera plan.
    # Cache only that prefix, never re-use motion from another feedback policy.
    cached, results = {}, {}
    for arm, args, policy, noise, fine in batch:
        speed,x,seed,tick,dv,source = args
        if source:
            state = pt.initiate(speed,x,seed,policy)
        else:
            key = (speed,x,seed)
            if key not in cached:
                state = pt.initiate(speed,x,seed,policy)
                until = pt.START+int((2.-x-.97)/speed/pt.DT)
                if pt.advance(state,until) or state[1].lift.prior.plans or state[1].map.travel>2.-x-.72:
                    # Reconstruct from zero when a plan could already be active.
                    state = pt.initiate(speed,x,seed,policy)
                cached[key] = state
            state = pt.fork(cached[key])
        results[arm] = train_pair(state,args,arm,policy,noise,fine)
    return results


class Learner:
    def __init__(self,arm):
        self.arm = arm
        self.w, self.m, self.v = np.zeros((3,*pt.SHAPE))
        self.queue = deque(maxlen=12*PAIRS)
        self.samples, self.log = [], []

    def tasks(self,seed,step,starts,order,noise):
        idx = int(order[step]) if self.arm=='no_curriculum' else step
        fine = idx>=SWITCH
        if step==SWITCH:
            self.queue.clear()
            self.m.fill(0.)
            self.v.fill(0.)
        hard = sorted(self.queue,key=lambda r:r['difficulty'],reverse=True)[:len(self.queue)//4]
        for i, start in enumerate(starts[idx]):
            if i%4==3 and hard and self.arm!='no_hard':
                start = pt.sample(np.random.default_rng([seed,3,step,i]),i,hard,fine)
            yield self.arm, start, self.w, noise[i], fine

    def update(self, results, eps, step, t, lr):
        pairs = [r[self.arm] for r in results]
        diff = np.array([a['reward']-b['reward'] for a,b in pairs])
        grad = np.einsum('i,ijk->jk',np.tanh(diff/1.5),eps)/PAIRS
        self.m = .85*self.m+.15*grad
        self.v = .98*self.v+.02*grad*grad
        self.w += lr*(self.m/(1-.85**t))/(np.sqrt(self.v/(1-.98**t))+1.e-8)
        for pair in pairs:
            for r in pair:
                row = dict(arm=self.arm,update=step+1,episode=len(self.samples)+1,**r)
                self.samples.append(row)
                if not r['source'] and not r['early']:
                    self.queue.append(row)
        batch = self.samples[-2*PAIRS:]
        self.log.append(dict(arm=self.arm,update=step+1,active=sum(r['active'] for r in batch),
                             early=sum(r['early'] for r in batch),
                             branches=sum(bool(r['source']) for r in batch),
                             mean_return=float(np.mean([r['reward'] for r in batch]))))


def train(out,jobs):
    out.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    learners = {seed:[Learner(arm) for arm in ARMS] for seed in SEEDS}
    plans = {seed:schedule(seed) for seed in SEEDS}
    for seed in SEEDS:
        (out/str(seed)).mkdir()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for step in range(UPDATES):
            fine = step>=SWITCH
            t = step+1-SWITCH*int(fine)
            f = 1.-(t-1)/((UPDATES-SWITCH if fine else SWITCH)-1)
            std,lr = (.006+.024*f,.0016+.009*f) if fine else (.012+.050*f,.003+.020*f)
            specs, draws = [], {}
            for seed, models in learners.items():
                eps = np.random.default_rng([seed,4,step]).standard_normal((PAIRS,*pt.SHAPE))
                draws[seed] = eps
                specs.extend(zip(*(m.tasks(seed,step,*plans[seed],eps*std) for m in models)))
            results = list(pool.map(worker,specs))
            for j,(seed,models) in enumerate(learners.items()):
                for model in models:
                    model.update(results[j*PAIRS:(j+1)*PAIRS],draws[seed],step,t,lr)
                    if step+1 in CHECKS:
                        save(out/str(seed)/f'{model.arm}-{step+1}.npz',model.w,model.arm)
            counts = [sum(models[j].log[-1]['active'] for models in learners.values()) for j in range(len(ARMS))]
            print(step+1,round(time.monotonic()-started,1),counts,flush=True)
    for key in ('samples','log'):
        pt.write_csv(out/(key+'.csv'),[dict(train_seed=seed,**r)
                     for seed,models in learners.items() for model in models for r in getattr(model,key)])
    info = dict(seeds=SEEDS,arms=ARMS,updates=UPDATES,switch=SWITCH,pairs=PAIRS,jobs=jobs,
                checkpoints=CHECKS,base_sha256=pt.digest(pt.BASE),episodes=len(SEEDS)*len(ARMS)*UPDATES*2*PAIRS,
                permutation={k:v[1].tolist() for k,v in plans.items()},seconds=round(time.monotonic()-started,2))
    (out/'training.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=8)
    args=parser.parse_args()
    train(args.out,args.jobs)
