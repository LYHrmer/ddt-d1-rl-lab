"""Straight D1 simulated control. P0 speed tracking and P1 six-axis support."""
import os
import math
import xml.etree.ElementTree as ET

import gymnasium as gym
import mujoco as mj
import numpy as np

from d1_gpu_lab import assets
from d1_gpu_lab.contract_spec import ACTION_SCALE
from d1_gpu_lab.native_io import NativeDeployIO
from .env import ROOT, Q0, P, D, LIMITS, SERVO_STEPS, SUBSTEPS

DT = .02
EDGE, END, HEIGHT = 2.5, 12., .040
R = assets.WHEEL_RADIUS
SCALE = np.array(ACTION_SCALE)
# P1 simulation permits larger calf flexion for clearance. Wheel and
# leg torque limits, actuator dynamics and the six-channel FIFO are unchanged.
SCALE[2::4] = .40
START, BRAKE, N = 10, 290, 350
SPRINT_RATE, SPRINT_TORQUE = 80., 8.  # Simulation-only wheel limits (rad/s, N m).
os.environ.setdefault("D1_MJCF_DIR", str(ROOT / ".d1-mjcf"))


def scene(step=True):
    if not step:
        return assets.make_model("flat")
    doc = ET.fromstring(assets.scene_xml(assets.TerrainConfig("step", step_height_m=HEIGHT)))
    box = doc.find(".//geom[@name='platform_0']")
    box.set("pos", f"{(EDGE+END)*.5} 0 {HEIGHT*.5}")
    box.set("size", f"{(END-EDGE)*.5} 1.65 {HEIGHT*.5}")
    return mj.MjModel.from_xml_string(ET.tostring(doc, encoding='unicode'))


def split_wheel_drive(ctrl,front_fraction,cap):
    """Share positive torque on each side, retaining braking and both motor limits.

    The request is issued during double support. Never reverse a brake to
    create traction or ask either wheel to absorb more than its headroom.
    """
    if not 0.<=front_fraction<=1.:
        raise ValueError('Invalid front torque share')
    moved=0.
    for i in (3,7):
        f,r=ctrl[i],ctrl[i+8]
        if f<0. or r<0.:
            continue
        total=f+r
        new=min(cap[i],max(total-cap[i+8],total*front_fraction))
        ctrl[i],ctrl[i+8]=new,total-new
        moved+=abs(new-f)
    return moved


class Plant:
    def __init__(self, m, *, fast_flat=False):
        # Limits are local to this plant. All other sessions retain their scale.
        self.wheel_scale = 34. if fast_flat else SCALE[3]
        self.scale = SCALE.copy()
        self.limits = LIMITS.copy()
        self.m = m
        self.d = mj.MjData(m)
        self.ids = assets.model_ids(m)
        self.w = list(self.ids.wheel_geoms)
        self.b = self.ids.base_body
        self.rest = assets.initial_qpos(m)
        self.jac = np.empty((3, m.nv))
        self.point = np.zeros(3)
        self.reset(0.)

    def reset(self, x):
        d = self.d
        self.scale[3::4] = self.wheel_scale
        self.limits[:] = LIMITS
        mj.mj_resetData(self.m, d)
        d.qpos[:] = self.rest
        d.qpos[0] = x
        mj.mj_forward(self.m, d)
        self.io = NativeDeployIO()
        self.tick = 0
        self.v = 0.
        self.brake = None
        self.last = np.zeros(6)
        self.last_legs = np.zeros((4,3))
        self.pending_share = self.applied_share = None
        self.transferred = 0.

    def enable_sprint(self):
        """Expand flat straight-line wheel authority until the next reset."""
        if self.scale[3] == SPRINT_RATE:
            return
        # The one-tick FIFO holds normalized targets. Preserve the physical
        # pending wheel command (including any steering) across the change.
        self.io.last_clipped[3::4] *= self.scale[3]/SPRINT_RATE
        self.scale[3::4] = SPRINT_RATE
        self.limits[3::4] = SPRINT_TORQUE

    def estimate(self):
        """Rolling constraints at the four lower rim points. Ignore all free translations."""
        d = self.d
        candidates = []
        for w in self.w:
            self.point[:] = d.geom_xpos[w]
            self.point[2] -= R
            mj.mj_jac(self.m, d, self.jac, None, self.point, self.m.geom_bodyid[w])
            # Free angular rates (gyro in body coordinates) and encoder rates only.
            candidates.append(-(self.jac[0, 3:] @ d.qvel[3:]))
        self.axle_v = ((candidates[0]+candidates[1])*.5, (candidates[2]+candidates[3])*.5)
        candidates.sort()
        measured = .5 * (candidates[1] + candidates[2])
        self.v += min(.11, max(-.11, measured - self.v))

    def pitch(self):
        return math.atan2(-self.d.xmat[self.b, 6], self.d.xmat[self.b, 0])

    def base_obs(self, cmd):
        return np.array([cmd, self.v, cmd-self.v, self.pitch()*10., self.d.qvel[4]*.3,
                         self.d.qvel[9:22:4].mean()/15., self.io.last_clipped[3]*(self.scale[3]/20.),
                         self.io.last_clipped[11]*(self.scale[11]/20.)], dtype=np.float32)

    def base_action(self, cmd, residual):
        # Viscous/friction feedforward, plus learned P0 correction during driving.
        if cmd > 0:
            self.brake = None
            return float(np.clip(cmd*.689 + .019 + .17*residual*min(1., abs(cmd-self.v)*8.), 0., 1.))
        if self.brake is None:
            self.brake = max(0., self.v)
        self.brake = max(0., self.brake - .052)
        return .69*self.brake

    def advance(self, base, delta, audit=None, *, steer=0., leg_offsets=None, drive_share=None):
        """delta per axle in rad, rad, rad/s. Apply exactly one 20 ms FIFO."""
        d = self.d
        targets = np.zeros(16)
        f, r = delta[:3], delta[3:]
        targets[1:8:4], targets[2:8:4], targets[3:8:4] = f[0]*4, f[1]/SCALE[2], base + f[2]/20
        targets[9::4], targets[10::4], targets[11::4] = r[0]*4, r[1]/SCALE[2], base + r[2]/20
        if leg_offsets is not None:
            # Four independent hip, thigh and calf targets in radians. The
            # normal command limiter and one-period delay still apply.
            legs = np.asarray(leg_offsets,dtype=float)
            if legs.shape!=(4,3) or not np.isfinite(legs).all():
                raise ValueError('Expected four finite leg targets')
            targets.reshape(4,4)[:,:3] = legs/SCALE[:3]
        if steer:
            # Differential wheel request in rad/s. Positive turns left.
            # Use the same normalized clipping, motor FIFO and torque limits.
            targets[3::8] -= steer/SCALE[3]
            targets[7::8] += steer/SCALE[3]
        if self.scale[3]!=SCALE[3]:
            targets[3::4] *= SCALE[3]/self.scale[3]
        action = self.io.issue(targets)*self.scale
        self.applied_share,self.pending_share=self.pending_share,drive_share
        self.transferred=0.
        dq = np.zeros(16)
        dq[3::4] = action[3::4]
        action[3::4] = 0.
        self.last_legs = action.reshape(4,4)[:,:3]
        q = Q0 + action
        for servo in range(SERVO_STEPS):
            d.ctrl[:] = np.clip(P*(q-d.qpos[7:23]) + D*(dq-d.qvel[6:22]), -self.limits, self.limits)
            if self.applied_share is not None:
                moved=split_wheel_drive(d.ctrl,self.applied_share,self.limits)
                self.transferred+=moved*self.m.opt.timestep*SUBSTEPS
            if audit is None:
                mj.mj_step(self.m, d, nstep=SUBSTEPS)
            else:
                for _ in range(SUBSTEPS):
                    mj.mj_step(self.m, d)
                    audit.record(self, action)
        self.last = np.array(delta)
        self.tick += 1
        mj.mj_forward(self.m, d)
        if not np.isfinite(d.qvel).all() or abs(d.time-self.tick*DT) > 1e-7:
            raise FloatingPointError("D1 integration error")
        self.estimate()
        floor = 0.
        if hasattr(self,'reference_ground'):
            floor = float(np.min(np.interp(d.geom_xpos[self.w,0],*self.reference_ground)))
        return bool(d.qpos[2]-floor<.25 or d.xmat[self.b,8]<math.cos(.90)
                    or assets.cpu_contacts(self.m,d)[1])


ZERO = np.zeros(6)


class SpeedEnv(gym.Env):
    """Train a small P0 wheel-rate correction around a fixed speed feedforward."""
    def __init__(self):
        self.plant = Plant(scene(False))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (8,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (1,), dtype=np.float32)

    @property
    def cmd(self):
        return self.speed if START <= self.plant.tick < 100 else 0.

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.plant.reset(0.)
        self.speed = float(self.np_random.uniform(.65,1.2))
        self.prev = 0.
        return self.plant.base_obs(self.cmd), {}

    def step(self, action):
        p, cmd = self.plant, self.cmd
        a = float(action[0])
        failed = p.advance(p.base_action(cmd, a), ZERO)
        error = abs(cmd - p.d.qvel[0])
        reward = .6 - 2*error - .03*a*a - .02*(a-self.prev)**2 - 10*failed
        self.prev = a
        return p.base_obs(self.cmd), float(reward), failed, p.tick >= 160, {}
