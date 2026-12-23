"""Paired D435 / IMU disturbances. No policy observes terrain, seed or scenario."""
from pathlib import Path

import numpy as np

from .drive_train import DriveAudit
from .mixed import course, episode, START, DT
from .random_select import scene
from .timing import TimingDriver
from .timing_eval import Recorder

BASELINE = Path(__file__).parent/'results/elevation/fit/elevation.npz'
MODES = ('clean','sensor','terrain','combined')
SIGMA_MM, DROP, BIAS_DEG, JITTER_DEG = 3., .15, .60, .12
RISE_MM, TREAD_MM = 4., 15.


def geometry(scenario,noise_seed):
    if scenario not in (*MODES,'depth'):
        raise ValueError(scenario)
    if scenario in ('clean','sensor'):
        return (.05,)*4,(.30,)*3
    rng = np.random.default_rng([noise_seed,1])
    rises = tuple(map(float,rng.uniform(50.-RISE_MM,50.+RISE_MM,4)*.001))
    # Draw the same gaps as terrain/combined for a one-factor control.
    gaps = tuple(map(float,rng.uniform(300.-TREAD_MM,300.+TREAD_MM,3)*.001))
    return ((.05,)*4 if scenario=='depth' else rises),gaps


def build_world(scenario,noise_seed):
    layout = geometry(scenario,noise_seed)
    if scenario in ('sensor','clean'):
        return scene(0.)
    return course('stairs',d435=True,stair_geometry=layout)


class Perturb:
    """One bias per run. Draw at each scheduled tick regardless of vehicle state."""
    def __init__(self,scenario,noise_seed):
        if scenario not in (*MODES,'depth'):
            raise ValueError(scenario)
        self.enabled = scenario in ('sensor','combined')
        self.imu,self.depth,self.loss = [np.random.default_rng([noise_seed,i]) for i in (2,3,4)]
        self.bias = self.imu.uniform(-BIAS_DEG,BIAS_DEG,2)
        self.dropped = self.frames = 0

    def __call__(self,tick,body,gravity,z):
        if z is not None:
            self.frames += 1
        if not self.enabled:
            return body,gravity,z
        pitch,roll = np.deg2rad(self.bias+self.imu.normal(0.,JITTER_DEG,2))
        c,s,a,b = np.cos(pitch),np.sin(pitch),np.cos(roll),np.sin(roll)
        gx,gy,gz = gravity
        g = np.array([c*gx-s*gz, a*gy+b*(s*gx+c*gz), -b*gy+a*(s*gx+c*gz)])
        body = body.copy()
        body[3] += 10.*pitch
        if z is not None:
            if self.loss.random()<DROP:
                self.dropped += 1
                z = None
            else:
                mm = np.rint(z*1000.+self.depth.normal(0.,SIGMA_MM,z.shape))
                z = np.where((z>0.)&(mm>=180.)&(mm<=5000.),mm*.001,0.)
        return body,g,z


def run_episode(weights,seed,speed,x,record=False,*,audit_type=DriveAudit,
                scenario='clean',noise_seed=0,configure=None,sensor_seed=None):
    world = build_world(scenario,noise_seed)
    sensor = Perturb(scenario,noise_seed if sensor_seed is None else sensor_seed)
    control = TimingDriver(seed,weights,d435=True)
    if configure is not None:
        configure(control)
    driver = Recorder(control,'auto')
    row,steps,frames = episode(world,driver,speed,START+round(5./speed/DT),x,
                               trace=record,trace_depth=False,perturb=sensor,audit_type=audit_type)
    driver.annotate(row,steps)
    row.update(dropped_frames=sensor.dropped,camera_frames=sensor.frames)
    return row,steps,frames
