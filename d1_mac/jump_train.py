"""Episode-return policy search for one short D1 hurdle in MuJoCo.

The cross-entropy method samples whole motor programs. Returns use physical
contacts, wheel and calf clearance and post-landing stability. No object position or
contact flag is baked into the 50 Hz action stream after triggering.

Run from the repository root with the project's Python and ATEC_ROOT set.

    python -m d1_mac.jump_train OUT --leg-clearance
    python -m d1_mac.jump_train OUT --evaluate
    python -m d1_mac.jump_train OUT --holdout

--evaluate compares the legacy jump, parameter mean before CEM, and OUT/motor.json
on the nominal setup, a height sweep, and two development distributions. The
separate --holdout sample uses a fresh seed after the reward design was frozen.
Every comparison uses the same driven approaches and physical collision model.
Trigger range here is exact. Perception, eligibility, and routing are tested by
the higher-level benchmark, outside this motor-only experiment.
"""
import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path
import time
from unittest.mock import patch

import mujoco as mj
import numpy as np

from . import nav_world
from .drive_server import Session, jump_legs
from .jump_motor import jump_action, trigger_distance
from .step_env import DT, ZERO

# mean, standard deviation, lower and upper limits. Units m, s, rad, ticks.
PARAMS = np.array([
    [.746,.010,.69,.84], [.285,.042,.12,.50],  # trigger intercept and velocity slope
    [.231,.012,.17,.25],[-.393,.010,-.4,-.33], # compression
    [.25,.016,.17,.25],[.35,.023,.28,.40], # front extension
    [.08,.018,-.03,.19],[.40,.015,.315,.4], # rear extension
    [5.,.48,4.,7.], [12.2,1.55,9.,17.], # push/tuck durations
    [.24,.034,.12,.25],[-.10,.085,-.245,.2], # tucked thigh targets
    [.073,.052,-.10,.19],[.095,.075,-.12,.30], # front landing
    [-.07,.065,-.24,.16],[-.29,.074,-.40,-.04], # rear landing
    [4.7,1.,2.,8.], # front-first touchdown duration
    [.005,.036,-.10,.13],[-.015,.038,-.12,.15],[-.115,.042,-.30,.02], # damping
    [.919,.055,.72,1.],[.95,.045,.72,1.],[.890,.042,.69,1.], # wheel rate fractions
])
SPEED = 1.28
STATE = mj.mjtState.mjSTATE_INTEGRATION


def decode(params):
    (lead,slope,ct,ck,ft,fk,rt,rk,push,tuck,tf,tr,lf,kf,lr,kr,landing,
     af,ar,ak,drive,kick,recover) = np.asarray(params).round(6).tolist()
    end = 14+round(push)
    land = end+round(tuck)
    damp = land+round(landing)
    frames = []
    for frame in range(50):
        if frame<14:
            u = (.11,.30,.55,.80,1.)[min(frame//2,4)]
            row = [u*ct,u*ck,u*ct,u*ck,drive]
        elif frame<end:
            row = [ft,fk,rt,rk,kick]
        elif frame<land:
            row = [tf,-.4,tr,-.4,kick]
        elif frame<damp:
            row = [lf,kf,lr,kr,recover]
        elif frame<damp+6:
            row = [af,ak,ar,ak,recover]
        else:
            row = [0.,0.,0.,0.,.90]
        frames.append([round(x,7) for x in row])
    return dict(version='D1-jump-1',runupMps=SPEED,triggerM=lead,triggerSlope=slope,
                ends=[14,end,land,50],frames=frames)


def original():
    frames = []
    for frame in range(50):
        f,_,r,_ = jump_legs(frame)
        frames.append([*f[1:],*r[1:],(13.79*1.20+.40)/20])
    return dict(version='D1-jump-1',runupMps=1.20,triggerM=.74,triggerSlope=0.,
                ends=[14,19,29,50],frames=frames)


def scene(case):
    speed,position,observe,height,depth = case
    rail = nav_world.box('hurdle',position,0.,depth/2,.82,height)
    with patch.dict(nav_world.CHALLENGES['nav_hub'],jump=[rail]):
        world = nav_world.course('nav_hub','jump')
    # The ordinary session keeps the manual jump gate out of motor training.
    return Session('nav_hub',world=world)


def approach(s,case):
    speed,position,observe,_,_ = case
    p = s.p
    for _ in range(240):
        gap = position-p.d.qpos[0]
        if gap<.54:
            return
        if gap<1.:
            rot = p.d.xmat[p.b].reshape(3,3)
            yield float(gap),s.sensors.forward_speed(rot)
        s.started,s.last_input = True,p.tick*DT
        s.request = (.40 if p.d.qpos[0]<observe else speed,0.,0.)
        s.step(s.last_input)
    raise RuntimeError('Approach stalled')


class Rollout:
    """Cache exact states from a driven approach, including the actuator FIFO."""
    def __init__(self,case,legs,domain=None):
        self.case = case
        s = scene(case)
        p = self.p = s.p
        if domain:
            from .p0_meter import apply_domain
            apply_domain(p,domain)
        self.rail = p.m.geom('barrier_'+str(len(s.world.boxes)-1)).id
        self.geoms = [p.w[0],p.w[2]]
        if legs:
            self.geoms.extend(p.m.body(name).geomadr[0] for name in ('FL_calf','RL_calf'))
        self.states = []
        for gap,v in approach(s,case):
            state = np.empty(mj.mj_stateSize(p.m,STATE))
            mj.mj_getState(p.m,p.d,state,STATE)
            self.states.append((gap,v,state,p.tick,p.io.last_clipped.copy(),p.v))

    def record(self,p,action):
        # Test contacts on *every* 2 ms step. During the crossing also
        # measure signed separation from selected geoms at 4 ms intervals.
        d = p.d
        if d.ncon and self.rail in d.contact.geom:
            self.hit = True
        if not self.crossing:
            return
        self.ticks += 1
        if self.ticks%2:
            return
        for geom in self.geoms:  # bilateral commands; validation checks both sides
            dist = mj.mj_geomDistance(p.m,d,geom,self.rail,.25,None)
            self.gap = min(self.gap,dist)
        self.flight += int(d.ncon==0)

    def score(self,w,actions):
        p = self.p
        for gap,v,state,tick,fifo,velocity in self.states:
            if gap<=trigger_distance(v,w):
                break
        else:
            return -50.
        mj.mj_setState(p.m,p.d,state,STATE)
        mj.mj_forward(p.m,p.d)
        p.tick,p.v = tick,velocity
        p.io.last_clipped[:] = fifo
        self.ticks,self.flight,self.hit,self.gap = 0,0,False,.25
        pitch = residual = rebound = 0.
        for i,(wheel,legs) in enumerate(actions):
            self.crossing = 12<=i<46
            failed = p.advance(wheel,ZERO,self,leg_offsets=legs)
            pitch = max(pitch,abs(p.pitch()))
            if failed or pitch>.50:
                return -30.
            if i>=43:
                rebound = max(rebound,abs(p.d.qvel[2]))
                residual = max(residual,abs(p.pitch()))
        if p.d.qpos[0]<self.case[1]+.43 or abs(p.d.qpos[2]-.447)>.06:
            return -18.
        return (120*min(.055,self.gap) - 2.5*self.hit - 5*pitch - 6*residual
                - .5*rebound - 4*abs(p.d.qvel[2]) - .65*abs(p.d.qvel[0]-SPEED)
                - .04*max(0,65-self.flight))


_cache = {}


def evaluate(task):
    x,cases,legs = task
    w = decode(x)
    actions = [jump_action(i,w) for i in range(50)]
    rewards = []
    for case in cases:
        if (case,legs) not in _cache:
            _cache[case,legs] = Rollout(case,legs)
        rewards.append(_cache[case,legs].score(w,actions))
    return .60*np.mean(rewards)+.40*min(rewards)


TRAIN = (
    (1.28,2.50,.15,.11,.04), (1.20,2.67,0.,.11,.04), (1.35,2.45,.12,.11,.04),
    (1.26,2.31,.17,.115,.045), (1.16,2.61,.16,.105,.04), (1.32,2.79,.20,.11,.05),
    (1.23,2.55,.21,.11,.044), (1.29,2.69,.08,.115,.04), (1.19,2.46,0.,.11,.05),
)
SELECT = ((1.28,2.50,.15,.11,.04),(1.28,2.50,0.,.11,.04),(1.15,2.39,.17,.11,.04),
          (1.35,2.57,.03,.11,.04),(1.21,2.51,.20,.11,.045),(1.31,2.84,0.,.112,.045))


def write(path,data):
    path.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')


def train(args):
    out = args.output
    out.mkdir(exist_ok=True,parents=True)
    rng = np.random.default_rng(args.seed)
    mean,sigma,lo,hi = PARAMS.T.copy()
    floor = .12*sigma
    best = -np.inf
    history = []
    start = time.perf_counter()
    with mp.get_context('spawn').Pool(args.workers) as pool:
        for i in range(args.iterations):
            cases = [TRAIN[0],*map(TRAIN.__getitem__,rng.choice(range(1,len(TRAIN)),2,replace=False))]
            samples = np.clip(rng.normal(mean,sigma,(args.population,len(mean))),lo,hi)
            samples[0] = mean
            if history:
                samples[1] = winner
            values = pool.map(evaluate,[(x,cases,args.leg_clearance) for x in samples],chunksize=2)
            order = np.argsort(values)[::-1]
            elite = samples[order[:max(4,args.population//5)]]
            mean = .20*mean+.80*elite.mean(axis=0)
            sigma = np.maximum(floor,.40*sigma+.60*elite.std(axis=0))
            nominees = [mean,*elite[:3]]
            ranking = pool.map(evaluate,[(x,SELECT,args.leg_clearance) for x in nominees],chunksize=1)
            if max(ranking)>best:
                best = float(max(ranking))
                winner = nominees[np.argmax(ranking)].copy()
                write(out/'motor.json',decode(winner))
            row = dict(iteration=i+1,top=round(float(max(values)),4),best=round(best,4),
                       elapsed=round(time.perf_counter()-start,2))
            history.append(row)
            print(row,flush=True)
            write(out/'motor_training.json',dict(seed=args.seed,iterations=args.iterations,legClearance=args.leg_clearance,
                  population=args.population,params=winner.round(6).tolist(),train=TRAIN,selection=SELECT,history=history))


def verify_trial(task):
    """Run from rest, keeping the normal actor and sensor loop alive at 50 Hz."""
    case,w = task
    speed,position,observe,_,_ = case
    s = scene(case)
    p,d = s.p,s.p.d
    rail = p.m.geom('barrier_'+str(len(s.world.boxes)-1)).id
    radius,half_width = p.m.geom_size[p.w[0],:2]
    advance,record = p.advance,s.sensors.record
    launch = None
    longest = streak = peak = pitch = start_x = flight = 0.
    gaps = [1.]*4
    # Duplicate MuJoCo's collision-mask filter for distance reporting only.
    # Real contacts are handled independently in Session for all geoms.
    m = p.m
    others = [j for j in range(m.ngeom) if m.geom_bodyid[j] and j not in p.w and
              ((m.geom_contype[j]&m.geom_conaffinity[rail]) or
               (m.geom_conaffinity[j]&m.geom_contype[rail]))]
    nearest = (1.,p.w[0])

    def drive(wheel,delta,sensors,*,steer,leg_offsets):
        if launch is not None and i-launch<50:
            wheel,leg_offsets = jump_action(i-launch,w)
            steer,delta = 0.,ZERO
        return advance(wheel,delta,sensors,steer=steer,leg_offsets=leg_offsets)

    def measure(plant,action):
        nonlocal longest,streak,peak,pitch,start_x,flight,nearest
        record(plant,action)
        if launch is None:
            return
        if d.ncon:
            streak = 0
        else:
            if not streak:
                start_x = d.qpos[0]
            streak += 1
            if streak>longest:
                longest,flight = streak,d.qpos[0]-start_x
        axis = np.abs(d.geom_xmat[p.w,8])
        bottoms = d.geom_xpos[p.w,2]-radius*np.sqrt(np.maximum(0.,1-axis**2))-half_width*axis
        peak = max(peak,min(bottoms))
        pitch = max(pitch,abs(math.degrees(p.pitch())))
        for j,k in enumerate(p.w):
            gaps[j] = min(gaps[j],mj.mj_geomDistance(m,d,k,rail,1.,None))
            if gaps[j]<nearest[0]:
                nearest = (gaps[j],k)
        for k in others:
            dist = mj.mj_geomDistance(m,d,k,rail,.5,None)
            if dist<nearest[0] and dist<.5:
                nearest = (dist,k)

    p.advance,s.sensors.record = drive,measure
    for i in range(300):
        vx = s.sensors.forward_speed(d.xmat[p.b].reshape(3,3))
        if launch is None and position-d.qpos[0]<=trigger_distance(vx,w):
            launch,gap,v0 = i,position-d.qpos[0],vx
        s.started,s.last_input = True,i*DT
        s.request = (.4 if d.qpos[0]<observe else speed,0.,0.)
        s.step(s.last_input)
        if s.terminal or (launch is not None and i-launch>=75):
            break
    if launch is None:
        raise RuntimeError('Approach stalled')
    passed = (d.qpos[0]>position+.5 and longest*p.m.opt.timestep>.20 and min(gaps)>0.
              and abs(d.qpos[2]-.447)<.01 and abs(d.qvel[0]-speed)<.10
              and abs(p.pitch())<.07 and i-launch>=75)
    return dict(result=s.terminal or ('passed' if passed else 'unstable'),
                triggerM=round(float(gap),5),approachMps=round(float(v0),5),
                flightS=round(longest*p.m.opt.timestep,4),flightM=round(float(flight),5),
                wheelPeakM=round(float(peak),5),peakPitchDeg=round(pitch,3),
                bodyBarGapM=round(nearest[0],5),nearestBody=m.body(m.geom_bodyid[nearest[1]]).name,
                wheelBarGapM=[round(v,5) for v in gaps],endX=round(float(d.qpos[0]),4),
                endMps=round(float(d.qvel[0]),5))


def verify(args):
    # The robot always starts from rest at x=0. Move the rail to vary run-up.
    # The 0.4 m/s command ends at 'observeM', including zero for a direct start.
    rng = np.random.default_rng(99371 if args.holdout else 124105)
    cases = [('nominal',(v,2.5,z,.11,.04)) for v,z in
             ((1.20,0.),(1.15,.15),(1.28,.15),(1.35,.15),(1.28,0.))]
    cases.extend(('height',(1.28,2.5,.15,h/100,.04)) for h in (5,8,10,12,13,14,15,16,17,18))
    if args.holdout:
        cases = []
    for subset in ('target','varied'):
        for _ in range(32):
            h,d = (.11,.04) if subset=='target' else rng.uniform([.06,.025],[.125,.06])
            case = (rng.uniform(1.15,1.35),rng.uniform(2.30,3.05),rng.uniform(0,.24),h,d)
            cases.append((subset,tuple(round(float(x),5) for x in case)))
    policies = dict(manual=original(),initial=decode(PARAMS[:,0]),
                    learned=json.loads((args.output/'motor.json').read_text()))
    with mp.get_context('spawn').Pool(args.workers) as pool:
        results = pool.map(verify_trial,[(c,w) for _,c in cases for w in policies.values()])
    rows = []
    for group,(v,x,z,h,d) in cases:
        rows.append(dict(group=group,commandMps=v,positionM=x,observeM=z,heightM=h,depthM=d,
                         **{name:results.pop(0) for name in policies}))
    write(args.output/('motor_holdout.json' if args.holdout else 'motor_eval.json'),rows)
    for key in dict.fromkeys(r['group'] for r in rows):
        group = [r for r in rows if r['group']==key]
        for name in policies:
            passed = [r[name] for r in group if r[name]['result']=='passed']
            margin = min((r['bodyBarGapM'] for r in passed),default=None)
            print(key,name,len(passed),'/',len(group),'min gap among passes (m)',margin)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--iterations',type=int,default=28)
    parser.add_argument('--population',type=int,default=36)
    parser.add_argument('--seed',type=int,default=72751)
    parser.add_argument('--workers',type=int,choices=range(1,5),default=4)
    parser.add_argument('--leg-clearance',action='store_true',help='Include lower leg geometry in clearance reward')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--evaluate',action='store_true',help='Recheck the development cases from rest')
    mode.add_argument('--holdout',action='store_true',help='Recheck independent cases from rest')
    args = parser.parse_args()
    if args.evaluate or args.holdout:
        verify(args)
    else:
        if args.iterations<1 or args.population<4:
            parser.error("Require at least one iteration and four sampled policies")
        train(args)
