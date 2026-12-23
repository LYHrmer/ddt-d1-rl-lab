"""One shared camera, two frozen actors and a causal lift scheduler."""
import argparse
import json
from pathlib import Path
import numpy as np
from .basic import load, Preview
from .atec_bridge import K_TASK_A, T_BODY_CAMERA, US, VS, Actor, PUBLISHED
from .step_env import START, DT, Plant
from .mixed_scene import course, sample, Sensors
from .mixed_audit import MixedAudit
from task_a.tools.d1g2_taska_edges import EdgeMap
from task_a.tools.d1g2_taska_sequence import SequenceLift


class Driver:
    def __init__(self, seed=42, mode='auto', *, d435=False):
        if mode not in ('auto','wheels','blind'):
            raise ValueError(mode)
        self.mode = mode
        self.follow = load(PUBLISHED/'basic/basic.npz')
        self.preview = Preview()
        if d435:
            from .d435 import K, R
            from .atec_bridge import pixels
            self.preview.rays = pixels(K) @ R.T
            self.map = EdgeMap(K)
        else:
            self.map = EdgeMap()
        self.lift = SequenceLift(Actor(PUBLISHED/f'p1-{seed}.npz'))

    def step(self, tick, body, speed, gravity, depth, base):
        if self.mode == 'blind':
            depth = None
        preview_depth = depth
        if getattr(self,'uses_grid',False) and depth is not None:
            from .elevation import PREVIEW_COLS
            preview_depth = depth[np.ix_(VS,US)] if depth.shape==(480,640) else depth[:,PREVIEW_COLS]
        look = self.preview.consume(tick,speed,gravity,preview_depth)
        edges = self.map.update(tick,speed,gravity,depth)
        inputs = np.r_[body,look].astype('f')
        wheel = float(np.clip(base+.14*self.follow(inputs)[0],0.,1.)) if body[0] else base
        delta = self.lift.step(body,wheel,edges)
        if self.mode=='wheels':
            delta = np.zeros(6)
        return wheel,delta,edges


class Episode:
    """A simulation can pause after observing a tick and resume before actuation."""
    def __init__(self,world,driver,speed,brake,start,audit_type,perturb,*,sensor_type=Sensors):
        p = self.p = Plant(world.model)
        p.reset(start)
        if getattr(world,'ground_relative',False):
            # Termination only. Never feed the collision profile to the actor.
            p.reference_ground = np.asarray(world.profile,dtype=float).T
        audit = audit_type(p,world.edges,brake)
        if hasattr(audit, "command"):
            audit.command = speed
        controller = getattr(driver,'driver',driver)
        self.sensor = sensor_type(audit,world.d435,elevation=getattr(controller,'uses_grid',False))
        self.driver,self.speed,self.start,self.brake = driver,speed,start,brake
        self.perturb = perturb
        self.max_seen = self.pulses = 0
        self.first = self.first_action = None
        self.lifting = self.term = False

    def observe(self,trace_depth=False):
        p,i = self.p,self.p.tick
        cmd = self.speed if START<=i<self.brake else 0.
        packet,points = self.sensor.depth(p,trace_depth)
        body,gravity = p.base_obs(cmd),-p.d.xmat[p.b].reshape(3,3)[2]
        if self.perturb is not None:
            body,gravity,packet = self.perturb(i,body,gravity,packet)
        wheel,delta,edges = self.driver.step(i,body,self.sensor.speed,gravity,
                                             packet,p.base_action(cmd,0.))
        if edges and self.first is None:
            self.first = i*20
        self.max_seen = max(self.max_seen,len(edges))
        return wheel,delta,edges,cmd,packet,points

    def advance(self,wheel,delta):
        active = bool(np.any(delta))
        if active and not self.lifting:
            self.pulses += 1
            if self.first_action is None:
                self.first_action = self.p.tick*20
        self.lifting = active
        self.term = self.p.advance(wheel,delta,self.sensor)

    def results(self):
        audit = self.sensor.audit
        row = dict(mode=self.driver.mode,speed=self.speed,start=self.start,first_fix_ms=self.first,
                   first_action_ms=self.first_action,most_edges=self.max_seen,bursts=self.pulses,
                   **audit.metrics(self.p,self.term))
        return row,audit.detail


def episode(world, driver, speed, brake, start=0., trace=False, *, observe_plan=None, audit_type=MixedAudit,
            perturb=None, trace_depth=True):
    run = Episode(world,driver,speed,brake,start,audit_type,perturb)
    frames = []
    for _ in range(brake+60):
        wheel,delta,edges,cmd,packet,points = run.observe(trace and trace_depth)
        if observe_plan is not None:
            observe_plan(float(run.p.d.qpos[0]))
        if trace:
            frames.append(sample(run.p,world,cmd,delta,edges,points))
            if trace_depth and world.d435 and packet is not None:
                frames[-1]['z_mm'] = np.rint(packet*1000).astype(int).tolist()
        run.advance(wheel,delta)
        if run.term:
            break
    if trace:
        frames.append(sample(run.p,world,0.,np.zeros(6),edges,None))
    return *run.results(),frames


def demo(out,stalled=False):
    speed,seed,x,layout,offset,grade = ((.60,43,.083,203,-.17,3.5) if stalled
                                       else (.70,42,0.,204,0.,4.))
    metrics = {}
    out.mkdir(exist_ok=True,parents=True)
    data = dict(dt=DT,stalled=stalled,camera=dict(K=K_TASK_A.tolist(),origin_body=T_BODY_CAMERA.tolist(),
                pitch_deg=30,us=US.tolist(),vs=VS.tolist()),scenes={})
    for kind,drive in [('stairs',5.0),('mixed',8.5)]:
        world = course(kind,seed=layout,grade=grade,offset=offset)
        metrics[kind] = {}
        clips = {}
        for mode in ('auto','wheels'):
            result,detail,frames = episode(world,Driver(seed,mode),speed,START+round(drive/speed/DT),start=x,trace=True)
            metrics[kind][mode] = dict(seed=seed,layout=layout,result=result,risers=detail)
            print(kind,mode,'passed',result['steps_passed'],'active',result['steps_active'],
                  'parked',result['park_pass'],flush=True)
            clips[mode] = frames
        data['scenes'][kind] = dict(profile=world.profile,clips=clips)
    (out/'demo.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    (out/'trace.json').write_text(json.dumps(data,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--stalled',action='store_true',help='Replay the observed 0.60 m/s stair stall')
    args = parser.parse_args()
    demo(args.out,args.stalled)
