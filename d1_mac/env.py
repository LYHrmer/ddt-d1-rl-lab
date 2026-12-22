"""Flat-ground speed tracking with D1 dynamics and a simplified PD controller."""
import math
import os
from pathlib import Path

import gymnasium as gym
import mujoco as mj
import numpy as np

from d1_gpu_lab.assets import LEGS, cpu_contacts, initial_qpos, make_model, model_ids
from d1_gpu_lab.contract_spec import PHYSICS_DT, POLICY_DT, SERVO_DT
from d1_gpu_lab.contract_spec import ACTION_SCALE, DEFAULT_Q, KD, KP, LEG_INDICES, TORQUE_LIMIT
from d1_gpu_lab.native_io import NativeDeployIO

ROOT = Path(__file__).resolve().parents[1]
START, BRAKE, HORIZON = 10, 140, 200
SERVO_STEPS = round(POLICY_DT / SERVO_DT)
SUBSTEPS = round(SERVO_DT / PHYSICS_DT)


# The full policy actively supports the legs. Here a fixed, stiffer *simulation*
# PD holds them instead. Retain the wheel gain and leg limits.
P, D = np.array(KP, dtype=float), np.array(KD, dtype=float)
P[list(LEG_INDICES)], D[list(LEG_INDICES)] = 450., 12.
Q0, LIMITS = np.asarray(DEFAULT_Q), np.array(TORQUE_LIMIT, dtype=float)
LIMITS[3::4] = 4.0  # cap torque for acceleration and braking on the flat course


class D1Flat(gym.Env):
    """A single signed wheel target shared across four wheels. No steering or leg RL."""
    def __init__(self):
        super().__init__()
        os.environ.setdefault("D1_MJCF_DIR", str(ROOT / ".d1-mjcf"))
        self.model = make_model("flat")
        if not math.isclose(self.model.opt.timestep, PHYSICS_DT):
            raise ValueError("Unexpected MuJoCo timestep")
        self.base = model_ids(self.model).base_body
        self.rest = initial_qpos(self.model)
        self.data = mj.MjData(self.model)
        self.action_space = gym.spaces.Box(-1., 1., (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.speed = float((options or {}).get("speed", self.np_random.uniform(.35, 1.15)))
        if not np.isfinite(self.speed):
            raise ValueError("Target speed must be finite")
        self.tick = 0
        self.io = NativeDeployIO()
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.rest
        mj.mj_forward(self.model, self.data)
        return self._observation(), {}

    @property
    def target(self):
        return self.speed if START <= self.tick < BRAKE else 0.

    def _observation(self):
        d = self.data
        # Simulation-only world longitudinal velocity is available on this straight track.
        return np.array([self.target, d.qvel[0], self.target - d.qvel[0],
                         d.qvel[9::4].mean() / 20., d.qvel[4] * .1,
                         self.io.last_clipped[3]], dtype=np.float32)

    def step(self, action):
        if self.tick >= HORIZON:
            raise RuntimeError("Call reset() after the end of an episode")
        if np.shape(action) != (1,) or not math.isfinite(float(action[0])):
            raise ValueError("Expected one finite wheel command")
        d, target = self.data, self.target
        issued = np.zeros(16)
        issued[3::4] = float(action[0])
        delayed = self.io.issue(issued)
        desired_dq = delayed * ACTION_SCALE  # leg channels remain zero
        for _ in range(SERVO_STEPS):
            torque = P * (Q0 - d.qpos[7:]) + D * (desired_dq - d.qvel[6:])
            d.ctrl[:] = np.clip(torque, -LIMITS, LIMITS)
            mj.mj_step(self.model, d, nstep=SUBSTEPS)
        self.tick += 1
        if not np.isfinite(d.qvel).all() or abs(d.time - self.tick * POLICY_DT) > 1e-7:
            raise FloatingPointError("MuJoCo diverged or reset during a step")
        # Evaluate the new pose and contacts, not the pre-integration state.
        mj.mj_forward(self.model, d)
        _, illegal, _ = cpu_contacts(self.model, d)
        upright = float(d.xmat[self.base, 8])
        failed = bool(illegal or d.qpos[2] < .25 or upright < math.cos(.90))
        vx = float(d.qvel[0])
        err = abs(target - vx)
        change = float(self.io.last_clipped[3] - delayed[3])
        reward = (1. - (1.5 if target == 0 else 1.) * err
                  - .02 * change**2 - .2 * (1. - upright) - 5. * failed)
        info = dict(vx=vx, target=target, error=err, nonwheel=bool(illegal))
        return self._observation(), reward, failed, self.tick >= HORIZON, info

    def frame(self, target):
        d = self.data
        legs = []
        for i, leg in enumerate(LEGS):
            pts = [d.body(leg + "_" + body).xpos[[0, 2]].tolist()
                   for body in ("thigh", "calf", "foot")]
            legs.append([*pts, float(d.qpos[10 + 4*i])])
        return dict(t=round(self.tick * POLICY_DT, 6), target=target, vx=float(d.qvel[0]),
                    x=float(d.qpos[0]), z=float(d.qpos[2]),
                    pitch=math.atan2(-d.xmat[self.base, 6], d.xmat[self.base, 0]), legs=legs)
