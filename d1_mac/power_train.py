"""Constrained episode-return CEM for a 50 Hz four-leg D1 jump option."""
import argparse
import math
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import mujoco as mj

from .jump_train import Rollout, STATE, TRAIN, SELECT, write
from .jump_motor import motor_weights, trigger_distance, jump_action, knee_load
from .jump_balance import balance_action
from .step_env import ZERO
from .p0_meter import _empty, _integrate, motor_parameters

OUT = Path(__file__).parent/'results/jump_power'
# initial, exploration, bounds. Timing is in policy periods, angles in radians.
DISTRIBUTION = dict(
    squatT=(.200,.014,.12,.25), squatK=(-.39,.019,-.4,-.24),
    frontT=(.248,.010,.16,.25), frontK=(.385,.016,.26,.4),
    rearT=(.086,.013,.01,.2), rearK=(.395,.015,.27,.4),
    axle=(0.,.14,-.75,.75), diagonal=(0.,.12,-.65,.65), side=(0.,.045,-.4,.4),
    duration=(5.45,.26,4.,7.), rearExtra=(0.,.16,-.85,.85),
    rise=(1.45,.24,.7,2.8), retract=(2.65,.52,.8,4.5),
    tuckF=(.245,.014,.11,.25), tuckR=(-.19,.025,-.25,-.04),
    approach=(.954,.044,.68,1.), push=(.936,.042,.65,1.),
    coast=(.74,.09,.38,1.), recover=(.84,.06,.57,1.),
    soften=(1.65,.38,1.,3.5), tuckK=(-.37,.022,-.4,-.25),
    rearKnee=(-.38,.016,-.4,-.25))


def decode(x):
    w = motor_weights()
    (a,b,ft,fk,rt,rk,ax,diag,side,duration,extra,rise,retract,
     tf,tr,drive,kick,coast,land,soft,k1,k2) = x
    # Orthogonal contrasts span the three independent leg delays about 14.
    axle = np.array([1.,1.,-1.,-1.])
    left = np.array([1.,-1.,1.,-1.])
    on = 14+axle*ax+left*side+left*axle*diag
    off = on+duration+(axle<0)*extra
    tick = np.arange(1,51)[:,None]
    extension = np.clip((tick-on)/rise,0,1)
    tuck = np.clip((tick-off)/retract,0,1)
    approach = np.repeat([.11,.30,.55,.8]+[1.]*21,2)
    legs = np.empty((50,4,2))
    for j,(c,f,r,u,v) in enumerate(((a,ft,rt,tf,tr),(b,fk,rk,k1,k2))):
        legs[:,:,j] = (approach[:,None]*c*(1-extension)
                       + (extension-tuck)*np.where(axle>0,f,r)
                       + tuck*np.where(axle>0,u,v))
    wheel = drive+(kick-drive)*extension.mean(1)+(coast-kick)*tuck.mean(1)
    # Taper the handover to the unchanged learned landing stabilizer.
    for i in range(31,50):
        old,targets = jump_action(i,w)
        blend = min(1.,(i-30)/soft)
        legs[i] = (1-blend)*legs[30]+blend*np.array(targets)[:,1:]
        wheel[i] = land if i<41 else old
    return dict(w,version='D1-power-1',parameters=dict(zip(DISTRIBUTION,x.tolist())),
                onsetTicks=on.tolist(),retractTicks=off.tolist(),
                frames=np.c_[wheel,legs.reshape(50,8)].round(7).tolist())


MOTOR = motor_parameters({})


class Trial(Rollout):
    def __init__(self,case,domain=None):
        super().__init__(case,True,domain)
        p = self.p
        self.geoms = list(p.w)+[p.m.body(l+'_calf').geomadr[0] for l in ('FL','FR','RL','RR')]
        self.start = next(row for row in self.states if row[0]<=trigger_distance(row[1]))
        mj.mj_setState(p.m,p.d,self.start[2],STATE)
        self.load = knee_load(p.d.qpos)
        self.tau = np.empty((500,16))
        self.omega = np.empty_like(self.tau)

    def record(self,p,action):
        d = p.d
        k = self.ticks
        self.tau[k] = d.qfrc_actuator[6:22]
        self.omega[k] = d.actuator_velocity
        if d.ncon:
            self.hit |= self.rail in d.contact.geom
            self.flight = 0
        else:
            self.flight += 1
            self.air = max(self.air,self.flight)
        if 125<=k<455 and k%5==0:
            for g in self.geoms:
                self.gap = min(self.gap,mj.mj_geomDistance(p.m,d,g,self.rail,.25,None))
        self.ticks += 1

    def run(self,actions):
        p = self.p
        d = p.d
        _,_,state,p.tick,fifo,p.v = self.start
        mj.mj_setState(p.m,d,state,STATE)
        mj.mj_forward(p.m,d)
        p.io.last_clipped[:] = fifo
        self.ticks = self.air = self.flight = 0
        self.hit,self.gap = False,.25
        tilt = residual = 0.
        for i,(wheel,legs) in enumerate(actions):
            rot = d.xmat[p.b].reshape(3,3)
            pitch = math.atan2(-rot[2,0],math.hypot(rot[0,0],rot[1,0]))
            roll = math.atan2(rot[2,1],rot[2,2])
            tilt = max(tilt,abs(pitch),abs(roll))
            if i>=42:
                residual = max(residual,abs(roll),abs(pitch))
            wheel,legs = balance_action(i,pitch,roll,d.qvel[3:6],wheel,legs)
            if p.advance(wheel,ZERO,self,leg_offsets=legs) or tilt>.45:
                return -100.
        if self.hit or d.qpos[0]<self.case[1]+.43 or abs(d.qpos[2]-.447)>.06:
            return -60.+100*self.gap-10*tilt
        st = _empty()
        t,v = self.tau,self.omega
        _integrate(st,np.zeros(49),(t*v,t*t,v*v),MOTOR)
        penalty = (st['peakW']/1250+st['peak100W']/750+st['batteryJ']/60
                   + 6*tilt+14*residual+abs(d.qvel[2])+.6*abs(d.qvel[0]-1.28)
                   + 35*abs(d.qpos[1])+12*abs(d.qpos[6])
                   + 195*max(0,.024-self.gap)+.06*max(0,140-self.air)
                   + 30*max(0,tilt-.102)+45*max(0,residual-.047))
        return -penalty


_cache = {}


def evaluate(task):
    x,cases = task
    w = decode(x)
    actions = [jump_action(i,w) for i in range(50)]
    returns = []
    for case in cases:
        if case not in _cache:
            _cache[case] = Trial(case)
        returns.append(_cache[case].run(actions))
    return float(.6*np.mean(returns)+.4*min(returns))


def train(args,objective=evaluate,scenarios=TRAIN,validation=SELECT,initial=None,
          floor_ratio=.09,policy_file='motor.json',log_file='training.json'):
    """Each generation uses the anchor and two rotating hard cases, then checks three finalists."""
    start = time.monotonic()
    out = args.output
    out.mkdir(exist_ok=True,parents=True)
    rng = np.random.default_rng(args.seed)
    mean,sd,lo,hi = np.array(list(DISTRIBUTION.values())).T.copy()
    if initial is not None:
        mean = initial
    floor = floor_ratio*sd
    count = len(scenarios)-1
    history = []
    best = -math.inf
    with mp.get_context('spawn').Pool(args.workers) as pool:
        for epoch in range(args.rounds):
            x = rng.normal(mean,sd,(args.population,len(mean))).clip(lo,hi)
            x[0] = mean
            cases = (scenarios[0],scenarios[1+epoch%count],scenarios[1+(epoch+3)%count])
            r = pool.map(objective,[(v,cases) for v in x],chunksize=1)
            elite = x[np.argsort(r)[-max(4,args.population//5):]]
            mean = .2*mean+.8*elite.mean(0)
            sd = np.maximum(.55*sd+.45*elite.std(0),floor)
            finalists = [mean,elite[-1],elite[-2]]
            scores = pool.map(objective,[(v,validation) for v in finalists])
            if max(scores)>best:
                best = max(scores)
                write(out/policy_file,decode(finalists[np.argmax(scores)]))
            history.append(dict(round=epoch,train=max(r),validation=max(scores),best=best))
            print(epoch,round(time.monotonic()-start,1),max(r),best,flush=True)
    write(out/log_file,dict(seed=args.seed,population=args.population,history=history,
                                  episodes=args.rounds*(3*args.population+3*len(validation)),
                                  elapsedS=time.monotonic()-start,workers=args.workers))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=80611)
    p.add_argument('--rounds',type=int,default=52)
    p.add_argument('--population',type=int,default=48)
    train(p.parse_args())
