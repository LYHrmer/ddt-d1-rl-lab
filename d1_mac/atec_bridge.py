"""Use the ATEC Task A camera & shared P1 terrain branch on native CPU MuJoCo."""
import os
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from .step_env import ROOT, Plant, scene, START, BRAKE, N, DT, EDGE, END, HEIGHT, ZERO
from .step_eval import Audit, sample
from .step_train import PPO

ATEC = Path(os.environ.get('ATEC_ROOT',ROOT.parent/'atec-robotics-projects')).resolve()
if not (ATEC/'task_a/tools/d1g2_taska_depth.py').is_file():
    raise ImportError('Set ATEC_ROOT to the matching atec-robotics-projects checkout')
sys.path.insert(0,str(ATEC))
from task_a.tools.d1g2_taska_depth import (T_BODY_CAMERA, K_TASK_A, US, VS, StepTracker,
                                            pixels, body_camera_rotation)
from task_a.tools.d1g2_taska_lift import Actor, encode


PUBLISHED = Path(__file__).parent/'results'


def load_base(path):
    """Deterministic P0 from plain NumPy arrays. No optimizer or Python objects."""
    with np.load(path,allow_pickle=False) as data:
        if data['schema'].item()!='D1-P0-speed-v1':
            raise ValueError('Expected a P0 speed model')
        layers = [(data[f'w{i}'],data[f'b{i}']) for i in range(3)]
        for (w,b),shape in zip(layers,((32,8),(32,32),(1,32))):
            if w.shape!=shape or b.shape!=(shape[0],) or not np.isfinite(w).all() or not np.isfinite(b).all():
                raise ValueError('Malformed P0 parameters')
    def predict(x):
        for i,(w,b) in enumerate(layers):
            x = w @ x + b
            if i < 2:
                x = np.tanh(x)
        return np.clip(x,-1.,1.)
    return predict


def export_policy(run,dest,stage='p1'):
    """Portable P0 or P1 actor export from the trusted local training run."""
    from .step_train import torch
    policy = PPO.load(run/(stage+'.zip'),device='cpu').policy
    layers = [l for l in policy.mlp_extractor.policy_net if isinstance(l,torch.nn.Linear)]
    layers.append(policy.action_net)
    arrays = {}
    for i,l in enumerate(layers):
        arrays[f'w{i}'] = l.weight.detach().numpy()
        arrays[f'b{i}'] = l.bias.detach().numpy()
    schema = {'p1':'D1-P1-gains-v1','p0':'D1-P0-speed-v1'}[stage]
    np.savez(dest,schema=schema,**arrays)
    actor = Actor(dest) if stage=='p1' else load_base(dest)
    check = np.random.default_rng(41).normal(size=(64,policy.observation_space.shape[0])).astype('f')
    np.testing.assert_allclose([actor(x) for x in check],policy.predict(check,deterministic=True)[0],atol=2e-6)
    return actor


class Camera:
    """Sparse pinhole depth acquisition at selected pixel centres including the nose."""
    def __init__(self):
        local = pixels(K_TASK_A).reshape(-1,3)
        self.cos = 1./np.linalg.norm(local,axis=1)
        self.body = np.einsum('ij,kj->ik',local*self.cos[:,None],body_camera_rotation(30.))
        self.dist = np.empty(len(local))
        self.hits = np.empty(len(local),np.int32)
        self.groups = np.array([1,0,0,1,1,0],np.uint8)

    def capture(self,p,origin,rotation):
        dirs = np.ascontiguousarray(np.einsum('ij,kj->ik',self.body,rotation))
        mj.mj_multiRay(p.m,p.d,origin,dirs.ravel(),self.groups,True,-1,self.hits,self.dist,
                       None,self.dist.size,5.)
        # Do not classify by hit ID. The detector only gets the camera Z samples.
        depth = np.maximum(0.,self.dist)*self.cos
        return depth.reshape(len(VS),len(US)),dirs


class DepthController:
    """Identical depth observations and motor prior at training and evaluation."""
    def __init__(self,p,base,mode='p1',trace=False):
        self.p, self.base, self.mode, self.trace = p, base, mode, trace
        self.camera, self.tracker = Camera(), StepTracker()
        self.occlusions = 0

    def observe(self,cmd):
        p, base, mode, trace = self.p, self.base, self.mode, self.trace
        camera, tracker, i, last = self.camera, self.tracker, p.tick, p.last
        occlusions = 0
        rot = p.d.xmat[p.b].reshape(3,3)
        origin = p.d.xpos[p.b]+rot@T_BODY_CAMERA
        packet = scan = None
        if i%5==0 and mode!='blackout':
            packet,dirs = camera.capture(p,origin,rot)
            occlusions += int(np.isin(camera.hits,np.flatnonzero(p.m.geom_group==4)).sum())
            if trace:
                scan = dict(depth=packet.ravel().round(6).tolist(),
                            points=(origin+dirs*np.maximum(0,camera.dist[:,None])).round(6).tolist())
        v = p.v
        if tracker.distance is not None and -.25<tracker.distance<.38:
            v = float(np.clip(p.axle_v[int(tracker.distance>.065)],tracker.last_v-.10,tracker.last_v+.10))
        tracker.update(i,v,-rot[2],packet)
        status = tracker.state()
        body = p.base_obs(cmd)
        wheel = p.base_action(cmd,float(base(body)[0]))
        obs,ref = encode(body,wheel,status,last,low_speed=mode!='original_timing')
        if not .034<=tracker.height<=.046:
            ref.fill(0.)
        self.occlusions += occlusions
        self.wheel, self.ref, self.origin, self.scan = wheel,ref,origin,scan
        return obs

    def correction(self,action):
        return self.ref*np.clip(action,-1.,1.)


def episode(p,base,actor,mode,x0,speed,trace=False):
    p.reset(x0)
    controller = DepthController(p,base,mode,trace)
    tracker = controller.tracker
    audit = Audit(p)
    frames,logs = [],[]
    first = None
    for i in range(N):
        cmd = (float(speed[i]) if isinstance(speed,np.ndarray) else speed) if START<=i<BRAKE else 0.
        obs = controller.observe(cmd)
        status = tracker.state()
        if status['confirmed'] and first is None:
            first = i
        wheel,ref = controller.wheel,controller.ref
        delta = ref if mode=="reference" else ref*actor(obs)
        if mode=='p0':
            delta = ZERO
        if mode=='no_legs':
            delta[[0,1,3,4]] = 0.
        if trace:
            frames.append(sample(p,cmd))
            logs.append(dict(**status,origin=controller.origin.tolist(),scan=controller.scan,delta=delta.tolist()))
        term = p.advance(wheel,delta,audit)
        if term:
            break
    if trace:
        frames.append(sample(p,0.))
        logs.append(dict(**tracker.state(),origin=(p.d.xpos[p.b]+p.d.xmat[p.b].reshape(3,3)@T_BODY_CAMERA).tolist(),scan=None,delta=ZERO.tolist()))
    return dict(mode=mode,speed=speed,x0=x0,first_fix_ms=None if first is None else first*20,
                cover_hits=controller.occlusions,**audit.metrics(p,term)),frames,logs


def run_batch(run,out,seed,matrix=True):
    import csv
    import json
    out.mkdir(exist_ok=True,parents=True)
    if run is None:
        base = load_base(PUBLISHED/f'p0-{seed}.npz')
        actor = Actor(PUBLISHED/f'p1-{seed}.npz')
    else:
        base = export_policy(run,out/f'p0-{seed}.npz','p0')
        actor = export_policy(run,out/f'p1-{seed}.npz')
    p = Plant(scene())
    clips,telemetry = {},{}
    for mode in ('p1','no_legs','p0'):
        _,frames,log = episode(p,base,actor,mode,1.3,.70,True)
        clips[mode],telemetry[mode] = frames,log
    trace = dict(dt=DT,edge=EDGE,end=END,height=HEIGHT,speed=.70,x0=1.3,seed=seed,
                 clips=clips,telemetry=telemetry,camera=dict(width=640,height=480,pitch_deg=30,
                 origin_body=T_BODY_CAMERA.tolist(),K=K_TASK_A.tolist(),us=US.tolist(),vs=VS.tolist()))
    (out/f'trace-{seed}.json').write_text(json.dumps(trace,separators=(',',':'),allow_nan=False))
    if not matrix:
        return
    with (out/f'audit-{seed}.csv').open('w',newline='') as f:
        writer = None
        for mode in ('p1','p0','no_legs','blackout','flat','original_timing','reference'):
            model = Plant(scene(False)) if mode=='flat' else p
            for speed in (.45,.50,.60,.70,.95):
                rows = []
                for x0 in (1.15,1.30,1.45):
                    row,_,_ = episode(model,base,actor,mode,x0,speed)
                    row = dict(seed=seed,**row)
                    if writer is None:
                        writer = csv.DictWriter(f,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    rows.append(row)
                print(seed,mode,speed, 'park/active',sum(r['park_pass'] for r in rows),
                      sum(r['active_pass'] for r in rows),flush=True)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--run',type=Path,help='Use a local SB3 training directory instead of the published actors.')
    parser.add_argument('--trace-only',action='store_true')
    a = parser.parse_args()
    run_batch(a.run,a.out,a.seed,not a.trace_only)
