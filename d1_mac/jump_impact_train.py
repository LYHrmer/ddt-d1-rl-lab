"""Episode-return CEM from matched navigation states just before touchdown."""
import argparse
from functools import lru_cache
import json
import math
import multiprocessing as mp
from pathlib import Path
import time
import mujoco as mj
import numpy as np

from .drive_server import Session,DT
from .grip_online import Online
from .jump_balance import balance_action
from .jump_impact import SCALE,blend,soften
from .jump_motor import jump_action
from .jump_recovery import recovery_weights
from .jump_train import STATE,write
from .p0_meter import apply_domain
from .power_train import ZERO,MOTOR,_empty,_integrate
from .power_stress import varied

HARD = (6,14,15,37,39,44)
ANCHORS = (0,2,4,9,13,19,26,32,40,47)


def training_cases():
    cases = list(varied(830479))
    batch = [cases[i] for i in HARD]+[dict(challenge='leap',pace=.55,domain={})]
    batch += [cases[i] for i in ANCHORS]
    return batch


def make_cases(site,cache):
    from .recovery_eval import run
    batch = training_cases()
    if cache.exists():
        records = json.loads(cache.read_text())
        if len(records)!=len(batch) or any(
                row.get('dt')!=60 or row.get('action')!='jump' or not row.get('trace') or
                any(row.get(k)!=v for k,v in case.items())
                for row,case in zip(records,batch)):
            raise ValueError('Unexpected navigation trace cache, use a new --cache file')
        return records
    records = run(site,'varied',False,rows=batch,baseline='recovery')
    cache.parent.mkdir(exist_ok=True,parents=True)
    cache.write_text(json.dumps(records))
    return records


class Drop:
    """Cache the exact camera-guided approach, actuator queue and contact state."""
    def __init__(self,row):
        s = Session('nav_hub',challenge=row['challenge'])
        s.crossing.weights = recovery_weights()
        s.grip = Online()
        apply_domain(s.p,row['domain'])
        pending = []
        self.tail = []
        for f in row['trace']:
            for j in range(row['dt']//20):
                pending.append(f['cmd'] if j==0 else None)
                cmd = pending.pop(0) if len(pending)>row['domain'].get('delay',0) else None
                if cmd is not None:
                    s.command(cmd,s.p.tick*DT)
                s.step(s.p.tick*DT)
                p = s.p
                if s.crossing.frame==30:
                    state = np.empty(mj.mj_stateSize(p.m,STATE))
                    mj.mj_getState(p.m,p.d,state,STATE)
                    self.start = state,p.tick,p.io.last_clipped.copy(),p.v
                    self.actions = [jump_action(i,s.crossing.program,s.crossing.load) for i in range(50)]
                    self.gains = s.crossing.program['gains']
                if s.crossing.phase=='done':
                    self.tail.append(p.io.last_clipped.copy())
            if len(self.tail)>=8:
                break
        self.p = p
        self.rail = s.rail_geom
        self.motion = np.empty((270,7))
        self.tau = np.empty((270,16))
        self.omega = np.empty_like(self.tau)
        self.ref = self.rollout(None)
        if not math.isclose(self.ref[0],row['landing']['impactG'],abs_tol=1e-6):
            raise ValueError('Mismatched touchdown replay')

    def record(self,p,action):
        d = p.d
        k = self.ticks
        self.ticks += 1
        if k<85 and k%3==0:
            for g in p.w[2:]:
                self.gap = min(self.gap,mj.mj_geomDistance(p.m,d,g,self.rail,.25,None))
        self.tau[k] = d.qfrc_actuator[6:22]
        self.omega[k] = d.actuator_velocity
        if d.ncon:
            self.hit |= self.rail in d.contact.geom
            if self.start_contact is None:
                self.start_contact = k
        r = d.xmat[p.b]
        self.motion[k] = r[6],r[7],d.qvel[2],d.qvel[3],d.qvel[4],not d.ncon,d.qacc[2]/9.81

    def rollout(self,pair):
        p = self.p
        d = p.d
        state,p.tick,fifo,p.v = self.start
        mj.mj_setState(p.m,d,state,STATE)
        mj.mj_forward(p.m,d)
        p.io.last_clipped[:] = fifo
        self.ticks,self.hit,self.start_contact = 0,False,None
        self.gap = .25
        for i in range(31,50):
            r = d.xmat[p.b]
            pitch = math.atan2(-r[6],math.hypot(r[0],r[3]))
            roll = math.atan2(r[7],r[8])
            if i==31:
                x = blend(pair,pitch,d.qvel[4]) if pair else None
            wheel,legs = balance_action(i,pitch,roll,d.qvel[3:6],*self.actions[i],self.gains)
            wheel,legs = soften(i,d.qvel[4],wheel,legs,x)
            if p.advance(wheel,ZERO,self,leg_offsets=legs):
                return None
        speed = d.qvel[0]
        # Replay only the following 160 ms of the previous driving commands
        # during search. Final evaluation runs the live navigator throughout.
        for u in self.tail[:8]:
            # advance executes the queued command. Restore the complete
            # successor including steering and leg offsets before the next step.
            if p.advance(u[3],ZERO,self):
                return None
            p.io.last_clipped[:] = u
        if self.hit or self.start_contact is None or self.start_contact>70:
            return None
        z = self.motion[self.start_contact:self.start_contact+200]
        y = np.abs(z[:,:6])
        bad = np.flatnonzero(np.any(y>[.01745,.01745,.15,.2,.2,.5],axis=1))
        settle = (bad[-1]+1)*.002 if len(bad) else 0.
        st = _empty()
        t,v = self.tau[:190],self.omega[:190]
        _integrate(st,np.zeros(49),(t*v,t*t,v*v),MOTOR)
        tilt = np.linalg.norm(y[:,:2],axis=1)*57.296
        return (z[:,6].max(),settle,tilt.max(),st['batteryJ'],st['peakW'],z[:,2].max(),
                tilt[65:].max(),y[70:150,2:5].mean(),abs(speed-1.28),y[145:,2:5].max(),self.gap)

    def score(self,pair):
        outcome = self.rollout(pair)
        if outcome is None:
            return -150.
        impact,settle,tilt,energy,peak,rebound,late,bounce,speed,end,gap = outcome
        a,b,c,e,_,*rest = self.ref
        loss = (2.6*impact+3*max(0.,impact-a)+15*settle+40*max(0.,settle-min(.23,b+.025))
                + 7*(settle>.294)+.57*tilt+1.5*max(0.,tilt-c)+1.05*late+7*bounce
                + 2.9*rebound+2.3*speed+4*end+.064*(energy-e)+.25*max(0.,energy-e)
                + .006*max(0.,peak-3050)+840*max(0.,self.ref[-1]+.0008-gap)
                + 240*max(0.,.02-gap)+3*max(0.,tilt-c-.03))
        return -loss


def init(path):
    global rows
    rows = json.loads(path.read_text())


@lru_cache(maxsize=20)
def trial(i):
    return Drop(rows[i])


def evaluate(task):
    pair,ids = task
    rewards = [trial(i).score(pair) for i in ids]
    return float(.65*np.mean(rewards)+.25*min(rewards)+.10*rewards[0])


def train(args):
    out = args.output
    out.mkdir(exist_ok=True,parents=True)
    make_cases(args.site,args.cache)
    scales = np.array(SCALE)
    zero = np.zeros_like(scales)
    rng = np.random.default_rng(args.seed)
    started = time.monotonic()
    level = args.mode=='level'
    def pair(x):
        return (x,fixed) if level else (fixed,x)
    fixed = np.array(json.loads(args.fixed.read_text())['residual']) if args.fixed else zero
    selection = [6,8,9,11,12,14,16,10] if level else [0,1,2,3,4,5,10,13]
    mean,sd = zero.copy(),scales*.78
    mean[2:4] = -.009,-.018
    mean[6:9] = -.035,-.012,-.045
    mean[11] = -.040
    history = []
    with mp.get_context('spawn').Pool(args.workers,initializer=init,initargs=(args.cache,)) as pool:
        initial = best = pool.apply(evaluate,((pair(zero),selection),))
        for epoch in range(args.rounds):
            batch = [6,7+epoch%3,11+epoch%6] if level else [epoch%6,(epoch+2)%6,(epoch+4)%6]
            x = rng.normal(mean,sd,(args.population,len(mean))).clip(-3*scales,3*scales)
            x[0] = mean
            rewards = pool.map(evaluate,[(pair(v),batch) for v in x],chunksize=1)
            elite = x[np.argsort(rewards)[-max(5,len(x)//5):]]
            mean = .18*mean+.82*elite.mean(0)
            sd = np.maximum(.54*sd+.46*elite.std(0),.038*scales)
            finalists = [mean,elite[-1]]
            scores = pool.map(evaluate,[(pair(v),selection) for v in finalists])
            if max(scores)>best:
                best = max(scores)
                write(out/(args.mode+'.json'),dict(residual=finalists[np.argmax(scores)].tolist()))
            history.append(dict(epoch=epoch,train=max(rewards),selection=max(scores),best=best))
            print(epoch,round(time.monotonic()-started,1),round(initial,3),round(best,3),flush=True)
    if not best>initial:
        raise RuntimeError('No improvement over baseline')
    write(out/(args.mode+'_training.json'),dict(history=history,seed=args.seed,workers=args.workers,
            baseline=initial,elapsedS=time.monotonic()-started,population=args.population,
            episodes=args.rounds*(3*args.population+2*len(selection))+len(selection)))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['level','pitched'])
    p.add_argument('site',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--fixed',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--population',type=int,default=38)
    p.add_argument('--rounds',type=int,default=48)
    p.add_argument('--seed',type=int,default=840621)
    train(p.parse_args())
