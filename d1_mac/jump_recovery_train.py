"""Episode-return policy search for clearance and stable touchdown on top of f791951.

Share the correction across both load endpoints. Keep the camera, launch gate,
motor queue, landing monitor and energy model identical to the baseline.
"""
import argparse
from functools import lru_cache
import json
import math
import multiprocessing as mp
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from .jump_train import write, STATE
from .jump_recovery import CENTER, SCALE, policy, light_fraction
from .jump_motor import jump_action, power_weights
from .jump_balance import balance_weights, balance_action
from .power_train import Trial, MOTOR, ZERO, _integrate, _empty


OUT = Path(__file__).parent/'results/jump_recovery'
# Each case is (bar position, mass, friction, damping, inertia, height, command).
NOM = (2.52,1.,None,1.,1.,.11,1.28)
REAR = (2.51,1.,None,1.,1.,.11,1.28)
TRAIN = (
    NOM, REAR, (2.38,1.06,.75,1.11,1.08,.11,1.27),
    (2.51,1.16,.38,1.18,1.19,.11,1.28), (2.47,.89,.49,.92,.90,.11,1.28),
    (2.54,.96,.77,1.06,.98,.113,1.28), (2.43,1.13,.42,.84,1.11,.11,1.28),
    (2.55,1.10,.6,1.16,1.1,.112,1.29), (2.46,.85,.53,1.1,.84,.11,1.27))
SELECT = (NOM,REAR,(2.44,.87,.57,.83,.88,.11,1.28),
          (2.49,1.17,.4,1.15,1.16,.11,1.28),(2.42,1.09,.66,.84,1.11,.11,1.29),
          (2.56,1.02,.71,1.12,1.04,.11,1.27),(2.62,1.14,.49,.96,1.1,.11,1.28),
          TRAIN[4],TRAIN[3])
LIGHT = (
    (2.50,.89,.39,.96,.91,.11,1.28),(2.47,.88,.43,.88,.86,.11,1.28),
    (2.61,.87,.81,1.02,.88,.11,1.28),(2.58,.92,.41,1.10,.94,.11,1.28),
    (2.35,.85,.37,.84,.84,.11,1.28),(2.46,.96,.54,.95,.97,.11,1.28),
    (2.62,.94,.74,.80,.93,.11,1.28),(2.49,.85,.64,1.18,.85,.11,1.28),
    (2.42,.91,.46,.97,.90,.11,1.28))
LIGHT_SELECT = (
    (2.43,.90,.38,1.15,.92,.11,1.28),(2.49,.87,.39,.86,.85,.11,1.28),
    (2.54,.89,.49,.84,.89,.11,1.28),(2.51,.86,.61,1.05,.85,.11,1.28),
    (2.52,.93,.45,.95,.94,.11,1.29),(2.39,.94,.82,1.13,.92,.11,1.28),
    (2.61,.85,.41,.97,.86,.11,1.28),(2.47,.88,.79,.85,.87,.11,1.28))


class LandingTrial(Trial):
    def __init__(self,setting):
        pos,mass,mu,damp,inertia,h,speed = setting
        super().__init__((speed,pos,.15,h,.04),dict(mass=mass,mu=mu,damping=damp,inertia=inertia))
        self.light = light_fraction(self.p.d.qpos)
        self.motion = np.empty((500,6))
        self.reference = self.rollout(power_weights(),balance_weights())

    def record(self,p,action):
        super().record(p,action)
        if self.air<65:
            return
        d = p.d
        if self.contact is None and d.ncon:
            self.contact = self.ticks-1
        if self.contact is not None:
            r = d.xmat[p.b]
            self.motion[self.ticks-1] = r[6],r[7],d.qvel[2],d.qvel[3],d.qvel[4],not d.ncon

    def rollout(self,w,gains):
        p = self.p
        d = p.d
        _,_,state,p.tick,fifo,p.v = self.start
        mj.mj_setState(p.m,d,state,STATE)
        mj.mj_forward(p.m,d)
        p.io.last_clipped[:] = fifo
        self.contact = None
        self.ticks = self.air = self.flight = 0
        self.hit,self.gap = False,.25
        peak = 0.
        for i in range(50):
            wheel,legs = jump_action(i,w,self.load)
            r = d.xmat[p.b]
            peak = max(peak,math.hypot(r[6],r[7]))
            if i>=31:
                theta = math.atan2(-r[6],math.hypot(r[0],r[3]))
                phi = math.atan2(r[7],r[8])
                wheel,legs = balance_action(i,theta,phi,d.qvel[3:6],wheel,legs,gains)
            if p.advance(wheel,ZERO,self,leg_offsets=legs) or peak>.40:
                return None
        if (self.hit or self.air<125 or not self.contact or self.contact>430
            or d.qpos[0]<self.case[1]+.43 or abs(d.qpos[2]-.447)>.055):
            return None
        st = _empty()
        t,v = self.tau,self.omega
        _integrate(st,np.zeros(49),(t*v,t*t,v*v),MOTOR)
        y = np.abs(self.motion[self.contact:])
        tilt = np.linalg.norm(y[:,:2],axis=1)
        bad = np.flatnonzero(np.any(y>np.array([.01745,.01745,.15,.20,.20,.5]),axis=1))
        settle = .002*(1+bad[-1]) if bad.size else 0.
        if bad.size and bad[-1]>=len(y)-2:
            settle = .4
        rebound = np.maximum(0.,self.motion[self.contact:,2])
        # A dense tail objective gives gradients in returns even at the settling threshold.
        loss = (62*tilt.max()+26*tilt.mean()+9*settle+float(rebound.max())*.55
                + 1.7*y[:,3:5].mean()+5*y[-25:,:2].max()+.65*y[-12:,2:5].max()
                + 30*abs(d.qpos[1])+12*abs(d.qpos[6])+.7*abs(d.qvel[0]-1.28)
                + 20*max(0.,peak-.097))
        return st,self.gap,loss,tilt.max(),settle

    def score(self,w):
        result = self.rollout(w,w['gains'])
        if result is None:
            return -100.
        st,gap,loss,tilt,settle = result
        base = self.reference[0] if self.reference else dict(peakW=3500,peak100W=1880,batteryJ=375)
        dj = st['batteryJ']-base['batteryJ']
        old_gap = self.reference[1] if self.reference else .015
        return -(loss + 315*max(0.,min(.037,old_gap+.005)-gap) + 350*max(0.,old_gap-gap)
                 + 200*max(0.,.021-gap) - 40*min(.04,gap)
                 + 48*max(0.,tilt-(self.reference[3] if self.reference else .05))
                 + .026*dj+.11*max(0.,dj-1.)
                 + .006*max(0.,st['peakW']-base['peakW'])
                 + .012*max(0.,st['peak100W']-base['peak100W']))


trial = lru_cache(maxsize=22)(LandingTrial)


def evaluate(task):
    x,cases,primary = task
    w = policy(x)
    if primary is None:
        scores = [trial(c).score(w) for c in cases]
    else:
        scores = []
        base = policy(primary)
        for case in cases:
            t = trial(case)
            blended = {k:(np.asarray(base[k])+t.light*(np.asarray(w[k])-base[k])).tolist()
                       for k in ('frames','gains')}
            scores.append(t.score(dict(base,**blended)))
    return float(.52*np.mean(scores)+.18*min(scores)+.30*scores[0])


def train(args):
    start = time.monotonic()
    out = args.output
    out.mkdir(exist_ok=True,parents=True)
    rng = np.random.default_rng(args.seed)
    mean,sd = CENTER.copy(),SCALE.copy()*.75
    mean[[1,5,18,23,24,25,26]] = -.009,-.04,-.046,-.008,.048,-.032,.008
    primary = None
    scenarios,selection = TRAIN,SELECT
    if args.light:
        primary = np.array(json.loads((out/'policy.json').read_text())['residual'])
        mean,sd = primary.copy(),SCALE.copy()*.70
        scenarios,selection = LIGHT,LIGHT_SELECT
    history = []
    with mp.get_context('spawn').Pool(args.workers) as pool:
        best = pool.apply(evaluate,((primary if args.light else np.zeros_like(mean),selection,primary),))
        initial = best
        for epoch in range(args.rounds):
            x = rng.normal(mean,sd,(args.population,len(mean))).clip(-3*SCALE,3*SCALE)
            x[0] = mean
            cases = (scenarios[epoch%2],scenarios[2+epoch%7],scenarios[2+(epoch+4)%7])
            r = pool.map(evaluate,[(v,cases,primary) for v in x],chunksize=1)
            elite = x[np.argsort(r)[-max(5,args.population//5):]]
            mean = .20*mean+.80*elite.mean(0)
            sd = np.maximum(.52*sd+.48*elite.std(0),.045*SCALE)
            finalists = [mean,elite[-1],elite[-2]]
            scores = pool.map(evaluate,[(v,selection,primary) for v in finalists])
            if max(scores)>best:
                best = max(scores)
                write(out/('light.json' if args.light else 'policy.json'),dict(residual=finalists[np.argmax(scores)].tolist()))
            history.append(dict(round=epoch,train=max(r),validation=max(scores),best=best))
            print(epoch,round(time.monotonic()-start,1),round(initial,4),round(max(r),4),round(best,4),flush=True)
    if not best>initial:
        raise RuntimeError('No improvement over the published policy')
    write(out/('light_training.json' if args.light else 'training.json'),dict(seed=args.seed,population=args.population,history=history,
          episodes=args.rounds*(3*args.population+3*len(selection))+len(selection),
          baseline=initial,elapsedS=time.monotonic()-start,workers=args.workers))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=93471)
    p.add_argument('--rounds',type=int,default=62)
    p.add_argument('--population',type=int,default=48)
    p.add_argument('--light',action='store_true')
    train(p.parse_args())
