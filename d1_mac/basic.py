"""Small forward-tracking PPO on four MuJoCo profiles, using Task A depth.

Train from ddt-d1-rl-mac with atec-robotics-projects next to this checkout.
    .venv_mac/bin/python -m d1_mac.basic mac_runs/basic42
    .venv_mac/bin/python -m d1_mac.basic_eval mac_runs/basic42
"""
import argparse
from collections import deque
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import gymnasium as gym
import mujoco as mj
import numpy as np

from d1_gpu_lab import assets
from .step_env import DT, Plant, START, ZERO
from .atec_bridge import Camera, T_BODY_CAMERA, K_TASK_A, pixels, body_camera_rotation
from task_a.tools.d1g2_taska_depth import level_axes

KINDS = ('flat', 'rough', 'up', 'down')
LEFT, RIGHT = 1.15, 2.15
STOP, END = 300, 360


def ground(kind, seed=0, grade=4.):
    """A one-metre exercise patch flanked by level approach and braking pads."""
    if kind not in KINDS:
        raise ValueError(kind)
    root = ET.fromstring(assets.scene_xml('flat'))
    world = root.find('worldbody')
    world.find("geom[@name='floor']").set('pos', '0 0 -0.6')
    if kind == 'rough':
        rng = np.random.default_rng(seed)
        xs = np.linspace(LEFT, RIGHT, 11)
        zs = np.r_[0., rng.uniform(.002, .018, 9), 0.]
    else:
        angle = dict(flat=0., up=grade, down=-grade)[kind]
        xs, zs = [LEFT, RIGHT], [0., (RIGHT-LEFT)*np.tan(np.radians(angle))]
    xs, zs = np.r_[-3., xs, 10.], np.r_[0., zs, zs[-1]]
    for i in range(len(xs)-1):
        assets._panel(world, f'ground_{i}', 0., xs[i], xs[i+1], zs[i], zs[i+1])
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


class Preview:
    """Estimate grade and roughness ahead, propagate samples with wheel odometry."""
    def __init__(self):
        self.camera = Camera()
        self.rays = pixels(K_TASK_A) @ body_camera_rotation(30.).T
        self.history = deque(maxlen=48)
        self.travel = 0.
        self.last_v = 0.

    def measure(self, z, gravity):
        valid = np.isfinite(z) & (z > .15) & (z < 3.)
        pts = (T_BODY_CAMERA + self.rays*np.where(valid,z,0.)[...,None]) @ level_axes(gravity)
        x, h = pts[...,0], pts[...,2]
        valid &= (x>.90) & (x<1.25) & (h>-.75) & (h<-.20)
        if valid.sum() < 45:
            return None
        x, h = x[valid], h[valid]
        mid = x.mean()
        x, h = x-mid, h-h.mean()
        grade = np.sum(x*h) / max(np.sum(x*x), 1e-8)
        rough = np.sqrt(np.mean((h-grade*x)**2))
        return float(mid), float(grade), float(rough)

    def update(self, p):
        z,gravity = None,None
        if p.tick%5 == 0:
            rot = p.d.xmat[p.b].reshape(3,3)
            z,_ = self.camera.capture(p, p.d.xpos[p.b]+rot@T_BODY_CAMERA, rot)
            gravity = -rot[2]
        return self.consume(p.tick,p.v,gravity,z)

    def consume(self,tick,speed,gravity,z):
        """Can share the 10 Hz frame and odometry with the step detector."""
        if tick:
            self.travel += .5*DT*(self.last_v+speed)
        self.last_v = speed
        if z is not None:
            fit = self.measure(z,gravity)
            if fit is not None:
                x,g,r = fit
                self.history.append((tick+2, self.travel+x, g, r))
        # Discard measurements outside the local strip or younger than 40 ms.
        def nearest(offset):
            d, grad, rough = .11, 0., 0.
            for ready, x, g, r in self.history:
                dx = abs(x-self.travel-offset)
                if ready<=tick and dx < d:
                    d, grad, rough = dx, g, r
            return grad, rough
        front, f = nearest(.20)
        rear, r = nearest(-.18)
        ahead, a = nearest(.45)
        return np.clip([10*rear, 10*front, 10*ahead, 100*max(f,r,a)],-2.,2.)


class BasicEnv(gym.Env):
    """Learn one wheel-speed correction to the P0 feedforward and brake law."""
    def __init__(self, kind):
        self.kind = kind
        self.plants = {}
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is None:
            options = dict(speed=self.np_random.choice([.45,self.np_random.uniform(.45,.85)],p=[.25,.75]),
                           x=self.np_random.uniform(-.06,.13),
                           layout=int(self.np_random.integers(8)), grade=float(self.np_random.choice((3.,4.,5.))))
        self.speed = options['speed']
        key = (options['layout'] if self.kind=='rough' else 0,
               options['grade'] if self.kind in ('up','down') else 0.)
        if key not in self.plants:
            self.plants[key] = Plant(ground(self.kind,*key))
        self.p = self.plants[key]
        self.p.reset(options['x'])
        self.preview = Preview()
        return self.observe(), {}

    @property
    def cmd(self):
        return self.speed if START<=self.p.tick<STOP else 0.

    def observe(self):
        return np.r_[self.p.base_obs(self.cmd), self.preview.update(self.p)].astype(np.float32)

    def step(self, action):
        cmd, p = self.cmd, self.p
        a = float(np.clip(action[0], -1., 1.))
        base = p.base_action(cmd,0.)
        wheel = np.clip(base+.14*a,0.,1.) if cmd else base
        failed = p.advance(wheel,ZERO)
        err = abs(cmd-p.d.qvel[0])
        reward = .4 - 6.*err - .03*a*a - 4.*failed
        if cmd:
            reward -= 5.*max(0.,cmd-p.d.qvel[0])
        return self.observe(),float(reward),failed,p.tick>=END,dict(error=float(err))


def export(model, dest):
    from .train import torch
    arrays = {}
    layers = list(model.policy.mlp_extractor.policy_net) + [model.policy.action_net]
    for i,layer in enumerate(l for l in layers if isinstance(l,torch.nn.Linear)):
        arrays[f'w{i}'] = layer.weight.detach().cpu().numpy()
        arrays[f'b{i}'] = layer.bias.detach().cpu().numpy()
    np.savez(dest, schema='D1-basic-12x1-v1', **arrays)
    check = np.random.default_rng(42).normal(size=(64,12)).astype('f')
    predict = load(dest)
    np.testing.assert_allclose([predict(x) for x in check],model.predict(check,deterministic=True)[0],atol=2.e-6)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        if data['schema'].item()!='D1-basic-12x1-v1':
            raise ValueError('Unexpected basic policy')
        layers = [(data[f'w{i}'],data[f'b{i}']) for i in range(3)]
    def predict(x):
        for i,(weight,bias) in enumerate(layers):
            x = weight @ x + bias
            if i<2:
                x = np.tanh(x)
        return np.clip(x,-1.,1.)
    return predict


def train(out, seed, steps):
    from stable_baselines3.common.logger import configure
    from .train import PPO, torch, DummyVecEnv, schedule, MonitorTraining
    if steps <= 0 or steps%512:
        raise ValueError('Use a positive multiple of 512')
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    env = DummyVecEnv([lambda k=k:BasicEnv(k) for k in KINDS])
    model = PPO('MlpPolicy',env,seed=seed,device='cpu',n_steps=128,batch_size=128,
                n_epochs=8,learning_rate=schedule,gamma=.94,gae_lambda=.9,
                policy_kwargs={'net_arch':[32,32],'log_std_init':-1.45})
    model.set_logger(configure(str(out),['csv']))
    export(model,out/'initial.npz')
    monitor = MonitorTraining()
    t = time.perf_counter()
    model.learn(total_timesteps=steps,callback=monitor)
    model.logger.close()
    stats = dict(seed=seed,steps=model.num_timesteps,seconds=round(time.perf_counter()-t,3),
                 kinds=KINDS,training_steps_per_kind=steps//4,device='cpu',
                 exploratory_first=monitor.rows[0],exploratory_last=monitor.rows[-1])
    model.save(out/'basic.zip')
    export(model,out/'basic.npz')
    (out/'training.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
    env.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--steps',type=int,default=65536)
    args = parser.parse_args()
    train(args.out,args.seed,args.steps)
