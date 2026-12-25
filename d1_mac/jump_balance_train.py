"""Optimize landing under paired angular impulses in real MuJoCo rollouts.

With ATEC_ROOT set, from the repository root:

    python -m d1_mac.jump_balance_train OUT --export-js OUT/jump_balance.js
    python -m d1_mac.jump_balance_train OUT --evaluate

After reviewing results, publish the pair OUT/balance.json and the exported JS
together. Run python -m unittest d1_mac.test_jump_balance for a parity check.
Only the controller input changes. Identical motor FIFO, torque saturation, and
collision geoms apply to both versions. Approach via the normal velocity actor,
then use Plant.advance directly, so the deployed feedback cannot run twice.
After frame 49, hold the baseline final wheel command and neutral legs for
400 ms to observe recovery. Positive work covers only the first 50 frames,
excludes run-up and is mechanical output, not an estimate of battery charge.
Pitch and roll peaks start at touchdown. Settle time starts there and ends
at the first continuously stable sample until observation ends (>=200 ms).
"""
import argparse
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import mujoco as mj

from .jump_train import approach, scene, STATE, write
from .jump_motor import jump_action, trigger_distance
from .jump_balance import balance_action

from .step_env import DT, ZERO

# Per phase: pitch/roll P and D, pitch/roll coupling to thigh targets.
# Followed by six symmetric compression and six axle corrections at 60 ms intervals.
MU = [.4,.014,.5,.012,-.3,-.3]*3 + [0.]*12
STD = [.62,.031,.60,.03,.55,.55]*3 + [.024,.024,.035,.030,.024,.015] + [.025,.03,.03,.025,.02,.015]
LIMITS = np.array([2.4,.095,2.2,.085,1.4,1.4]*3 + [.068]*6 + [.055]*6)
ACTIONS = [jump_action(i) for i in range(50)]
RUN = (1.28,2.5,.15,.11,.04)
SLOW = (1.19,2.38,.07,.11,.04)
FAST = (1.35,2.73,.22,.11,.04)
# Each tuple holds an approach, onset tick, duration in ticks and world
# roll/pitch disturbance torques in N m, applied to the torso.
CLEAN = (RUN,35,2,0.,0.)
TRAIN = ((RUN,32,2,24.,42.),(SLOW,33,2,-28.,-48.),(FAST,34,2,36.,-53.),
         (RUN,35,2,-39.,54.),(SLOW,36,2,39.,-48.),(FAST,37,2,-32.,55.),
         (RUN,38,2,35.,48.),(SLOW,39,2,-40.,-52.))
SELECT = (CLEAN,(RUN,32,2,-22.,-48.),(SLOW,34,2,36.,55.),
          (FAST,35,2,-35.,-54.),(RUN,37,2,29.,-53.),(RUN,39,2,-33.,51.))


def attitude(p):
    r = p.d.xmat[p.b]
    return math.atan2(-r[6],math.hypot(r[0],r[3])),math.atan2(r[7],r[8])


def power(d):
    # Rectify each joint separately: braking at one joint cannot cancel
    # positive output at others. MuJoCo supplies force and velocity at t.
    return float(np.maximum(d.actuator_force*d.actuator_velocity,0.).sum())


class Sample:
    def __init__(self,case):
        self.case = case
        s = scene(case)
        p = self.p = s.p
        self.rail = p.m.geom('barrier_'+str(len(s.world.boxes)-1)).id
        for gap,speed in approach(s,case):
            if gap<=trigger_distance(speed):
                break
        else:
            raise RuntimeError('No jump trigger')
        self.x0 = p.d.qpos[0]
        self.work = 0.
        self.hit = self.landed = False
        self.details = False
        self.frame = 0
        for frame in range(31):
            wheel,legs = ACTIONS[frame]
            if p.advance(wheel,ZERO,self,leg_offsets=legs) or self.hit:
                raise RuntimeError('Failed before landing')
        self.prework = self.work
        self.state = np.empty(mj.mj_stateSize(p.m,STATE))
        mj.mj_getState(p.m,p.d,self.state,STATE)
        self.tick,self.fifo,self.v = p.tick,p.io.last_clipped.copy(),p.v

    def record(self,p,action):
        d = p.d
        dt = p.m.opt.timestep
        self.work += power(d)*dt
        if d.ncon and self.rail in d.contact.geom:
            self.hit = True
        if not self.details and self.frame<35:
            return
        self.n += 1
        if d.ncon and not self.landed:
            self.landed = True
            self.touch = self.n
        if self.landed:
            pitch,roll = map(abs,attitude(p))
            self.pitch = max(self.pitch,pitch)
            self.roll = max(self.roll,roll)
            self.peak = max(self.peak,math.hypot(pitch,roll))
            if not self.details:
                return
            if (max(pitch,roll)>math.radians(1.) or max(abs(d.qvel[3]),abs(d.qvel[4]))>.20
                    or abs(d.qvel[2])>.15 or not d.ncon):
                self.unstable = self.n

    def run(self,gains,event,details=False,*,capture=None,replay=None):
        _,onset,span,tx,ty = event
        p = self.p
        d = p.d
        mj.mj_setState(p.m,d,self.state,STATE)
        mj.mj_forward(p.m,d)
        p.tick,p.v = self.tick,self.v
        p.io.last_clipped[:] = self.fifo
        self.details = details
        self.work = self.prework
        self.landed = self.hit = False
        self.n = self.unstable = self.touch = 0
        self.pitch = self.roll = self.peak = 0.
        cost = 0.
        last = 0
        for i in range(31,70 if details else 54):
            self.frame = i
            d.xfrc_applied[p.b,3:5] = (tx,ty) if onset<=i<onset+span else (0.,0.)
            wheel,legs = ACTIONS[min(i,49)]
            if gains is not None:
                wheel,legs = balance_action(i,*attitude(p),d.qvel[3:6],wheel,legs,gains)
            if capture is not None:
                capture.append((wheel,legs))
            if replay is not None:
                wheel,legs = replay[i-31]
            failed = p.advance(wheel,ZERO,self,leg_offsets=legs)
            if failed or self.hit:
                break
            if i==49:
                jump_work = self.work
                dx = d.qpos[0]-self.x0
            if i<35:
                continue
            pitch,roll = attitude(p)
            tilt = math.hypot(pitch,roll)
            rate = math.hypot(d.qvel[3],d.qvel[4])
            cost += (1. if i<42 else 1.6)*(tilt*4+.042*rate+.043*abs(d.qvel[2]))
            if tilt>.017 or rate>.2 or abs(d.qvel[2])>.15 or not d.ncon:
                last = i
        if not details:
            if failed or self.hit or d.qpos[0]<self.case[1]+.43:
                return -50.
            return -(cost+16*self.peak+(17+20*(event==CLEAN))*self.pitch
                     +.075*max(0,last-36)+.009*(jump_work-self.prework)+2.*abs(d.qvel[0]-1.28))
        passed = bool(not self.hit and not failed and self.landed and d.qpos[0]>self.case[1]+.5)
        stable = passed and (self.n-self.unstable)*p.m.opt.timestep>=.20
        return dict(passed=passed,settled=stable,
                    settleS=round(max(self.unstable+1-self.touch,0)*p.m.opt.timestep,4) if stable else None,
                    pitchDeg=round(math.degrees(self.pitch),4),rollDeg=round(math.degrees(self.roll),4),
                    tiltDeg=round(math.degrees(self.peak),4),
                    positiveJ=round(jump_work,4) if passed else None,
                    distanceM=round(float(dx),5) if passed else None,
                    endMps=round(float(d.qvel[0]),5))


_cache = {}


def score(task):
    gains,batch = task
    values = []
    for event in batch:
        case = event[0]
        if case not in _cache:
            _cache[case] = Sample(case)
        values.append(_cache[case].run(gains,event))
    return .6*np.mean(values)+.25*min(values)+.15*values[0]


def train(args):
    rng = np.random.default_rng(args.seed)
    mean,std = np.array(MU),np.array(STD)
    start = time.perf_counter()
    history = []
    best = -math.inf
    with mp.get_context('spawn').Pool(args.workers) as pool:
        for i in range(args.iterations):
            batch = [CLEAN,*map(TRAIN.__getitem__,rng.choice(len(TRAIN),3,replace=False))]
            candidates = np.clip(rng.normal(mean,std,(args.population,len(mean))),-LIMITS,LIMITS)
            candidates[0] = mean
            if history:
                candidates[1] = winner
            rewards = pool.map(score,[(g,batch) for g in candidates],chunksize=2)
            elite = candidates[np.argsort(rewards)[::-1][:args.population//5]]
            mean = .8*elite.mean(axis=0)+.2*mean
            std = np.maximum(np.array(STD)*.08,.6*elite.std(axis=0)+.4*std)
            choices = np.array([mean,*elite[:3]]).round(7)
            ranking = pool.map(score,[(g,SELECT) for g in choices],chunksize=1)
            if max(ranking)>best:
                best = float(max(ranking))
                winner = choices[np.argmax(ranking)]
                write(args.output/'balance.json',dict(gains=winner.tolist()))
            row = dict(iteration=i+1,score=round(best,5),elapsed=round(time.perf_counter()-start,2))
            history.append(row)
            print(row,flush=True)
            write(args.output/'training.json',dict(seed=args.seed,population=args.population,
                                                  iterations=args.iterations,history=history))


def flat_work(speed):
    """Cruising work between x near 1 m and 4 m in an unobstructed straight lane."""
    s = scene((speed,5.2,.15,.11,.04))
    p = s.p
    record = s.sensors.record
    total = 0.

    def integrate(plant,action):
        nonlocal total
        total += power(plant.d)*plant.m.opt.timestep
        record(plant,action)

    s.sensors.record = integrate
    for i in range(250):
        s.started,s.last_input,s.request = True,i*DT,(speed,0.,0.)
        s.step(i*DT)
        if s.terminal:
            raise RuntimeError('Flat run interrupted')
        if i==80:
            x0 = p.d.qpos[0]
            total = 0.
        if p.d.qpos[0]>=4.:
            break
    dx = float(p.d.qpos[0]-x0)
    return dict(commandMps=speed,distanceM=round(dx,5),positiveJ=round(total,4),
                positiveJPerM=round(total/dx,4))


def trial(task):
    event,gains = task
    sample = Sample(event[0])
    # Replay the corrected nominal motor sequence for this exact approach but
    # without further observations. This isolates the feedback contribution.
    trace = []
    sample.run(gains,(*event[:3],0.,0.),True,capture=trace)
    return dict(event=event,old=sample.run(None,event,True),
                frozen=sample.run(None,event,True,replay=trace),
                closed=sample.run(gains,event,True))


def evaluate(args):
    gains = json.loads((args.output/'balance.json').read_text())['gains']
    seed = 41783
    rng = np.random.default_rng(seed)
    tasks = [(CLEAN,gains)]
    for _ in range(64):
        v,x,z = rng.uniform([1.15,2.30,0.],[1.35,3.05,.24])
        case = (round(float(v),5),round(float(x),5),round(float(z),5),.11,.04)
        # Roll/pitch impulses have independent signs. Onsets span final
        # descent, touchdown and rebound. Durations range from 20 to 60 ms.
        onset = int(rng.integers(32,42))
        span = int(rng.integers(1,4))
        tx,ty = rng.uniform([15.,21.],[41.,55.])*rng.choice([-1.,1.],2)
        tasks.append(((case,onset,span,round(float(tx),4),round(float(ty),4)),gains))
    with mp.get_context('spawn').Pool(args.workers) as pool:
        rows = pool.map(trial,tasks)
    summary = {}
    for key in ('old','frozen','closed'):
        subset = [row[key] for row in rows[1:]]
        group = dict(passed=sum(r['passed'] for r in subset),settled=sum(r['settled'] for r in subset))
        for name in ('settleS','pitchDeg','rollDeg','tiltDeg','positiveJ','distanceM'):
            values = [r[name] for r in subset if r[name] is not None]
            group[name] = dict(mean=round(float(np.mean(values)),5),
                               p95=round(float(np.quantile(values,.95)),5),
                               worst=max(values),n=len(values))
        summary[key] = group
    flat = [flat_work(speed) for speed in (.80,1.28)]
    report = dict(seed=seed,flat=flat,nominal=rows[0],holdout=summary)
    write(args.output/'summary.json',report)
    write(args.output/'holdout.json',rows[1:])
    print(json.dumps(report,indent=2))


def export_js(output,path):
    source = Path(__file__).with_name('jump_balance.js').read_text()
    gains = json.loads((output/'balance.json').read_text())['gains']
    prefix,old = source.split('const gains=',1)
    _,rest = old.split(';',1)
    path.write_text(prefix+'const gains='+json.dumps(gains,separators=(',',':'))+';'+rest)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,choices=range(1,5),default=4)
    parser.add_argument('--seed',type=int,default=8375)
    parser.add_argument('--iterations',type=int,default=42)
    parser.add_argument('--population',type=int,default=36)
    parser.add_argument('--evaluate',action='store_true')
    parser.add_argument('--export-js',type=Path,help='Write the action module with the trained coefficients')
    args = parser.parse_args()
    if args.iterations<1 or args.population<15:
        parser.error('Require positive iterations and at least three elite candidates')
    args.output.mkdir(parents=True,exist_ok=True)
    if args.evaluate:
        evaluate(args)
    else:
        train(args)
    if args.export_js:
        export_js(args.output,args.export_js)
