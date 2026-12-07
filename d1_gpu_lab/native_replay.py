"""Capture native D1 sensor and render frames using the archived deployment contract."""

from dataclasses import dataclass
import hashlib
import math

import mujoco as mj
import numpy as np

from .assets import LANE_SPACING, cpu_depth_rays, initial_qpos, model_ids
from .contract_spec import POLICY_DT
from .eval_hard_cpu import RUBRIC, contact_tick
from .eval_native_cpu import TICKS, command
from .map_geometry import DEPTH_DIRECTIONS, RAY_MAX
from .native_io import NativeDeployIO, NativeElevationMap, native_torque


@dataclass(frozen=True)
class ReplayFrame:
    qpos: np.ndarray
    qvel: np.ndarray
    command_x: float
    last_action: np.ndarray
    ranges: np.ndarray | None
    elevation: np.ndarray | None
    forward_speed: float
    nonwheel_steps: int
    wheels_far_side: tuple[bool, ...]
    fallen: bool


def record_replay(model, session, scale, scene, x_start, *, perceptive, blackout=False, ticks=TICKS, command_at=command):
    """A 50 Hz capture with native 250 Hz PD, 500 Hz integration and one action tick of delay."""
    _, lane, section, edge = scene
    if not 1 <= ticks <= TICKS or (blackout and not perceptive):
        raise ValueError("Invalid native playback request")
    ids = model_ids(model)
    wheels = {g: i for i, g in enumerate(ids.wheel_geoms)}
    terrain = set(ids.terrain_geoms)
    target = model.geom(f"platform_hard_{lane}_{section}").id if section is not None else None
    data = mj.MjData(model)
    data.qpos[:] = initial_qpos(model, lane, x_start=x_start)
    data.mocap_pos[0, 1] = -LANE_SPACING * lane
    data.qpos[1] += data.mocap_pos[0, 1]
    mj.mj_forward(model, data)
    initial_state = hashlib.sha256(np.concatenate((data.qpos, data.qvel, data.mocap_pos.ravel())).tobytes()).hexdigest()
    io = NativeDeployIO()
    mapping = NativeElevationMap() if perceptive else None
    missing = np.full(len(DEPTH_DIRECTIONS), RAY_MAX, dtype=np.float32)
    loaded, force = np.zeros(4, dtype=bool), np.zeros(6)
    nonwheel, fallen = 0, False
    tilt_cos = math.cos(RUBRIC["tilt_limit_rad"])
    frames, cruise, park = [], [], []
    rollback, park_x = 0., None
    action_scale = scale * 4
    elevation = None
    for tick in range(ticks + 1):
        mj.mj_kinematics(model, data)
        rotation = data.xmat[ids.base_body].reshape(3, 3)
        gyro, joints, rates = data.qvel[3:6], data.qpos[7:], data.qvel[6:]
        gravity = -rotation[2, :]
        scan = None
        if mapping is not None and tick < ticks:
            if mapping.sample_due:
                scan = missing if blackout else cpu_depth_rays(model, data)
            elevation = mapping.update(rates[3::4], gyro, gravity, scan)
        vx = command_at(tick)
        speed = float(rotation[:, 0] @ data.qvel[:3])
        frames.append(ReplayFrame(data.qpos.copy(), data.qvel.copy(), vx, io.last_clipped.copy(),
                                  scan, elevation, speed, nonwheel, tuple(bool(v) for v in loaded), bool(fallen)))
        if tick == ticks:
            break
        packed = io.observe(gyro, gravity, (vx, 0., 0.), joints, rates, elevation)
        if not np.isfinite(packed).all():
            raise FloatingPointError(f"Nonfinite native observation at tick {tick}")
        (action,) = session.run(["nn_output"], {"actor_obs": packed})
        if action.shape != (1, 16) or not np.isfinite(action).all() or np.abs(action).max() > 1. + 1e-7:
            raise FloatingPointError(f"Invalid native action at tick {tick}")
        delayed = io.issue(action[0])
        if 75 <= tick < 225:
            cruise.append(speed)
        if tick == 250:
            park_x = float(data.qpos[0])
        for substep in range(10):
            if substep % 2 == 0:
                data.ctrl[:] = native_torque(delayed, data.qpos[7:], data.qvel[6:], action_scale=action_scale)
            mj.mj_step(model, data)
            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                raise FloatingPointError(f"Nonfinite native state at tick {tick}, substep {substep}")
            nonwheel += int(contact_tick(model, data, wheels, terrain, target, edge, loaded, force))
            fallen |= data.xmat[ids.base_body, 8] < tilt_cos or data.qpos[2] < .10
            if park_x is not None:
                park_x = max(park_x, float(data.qpos[0]))
                rollback = max(rollback, park_x - float(data.qpos[0]))
            if tick * 10 + substep + 1 >= 2750:
                park.append(float(np.linalg.norm(data.qvel[:2])))
    if any(w.number for w in data.warning):
        raise ValueError("Native replay produced a MuJoCo warning")
    return frames, dict(initial_state_sha256=initial_state, physics_steps=ticks * 10, fallen=bool(fallen),
                        nonwheel_contact_steps=nonwheel, wheels_far_side=list(frames[-1].wheels_far_side) if target is not None else None,
                        cruise_mean_m_s=float(np.mean(cruise)) if cruise else None,
                        parking_peak_m_s=max(park, default=None), parking_rollback_m=rollback if park_x is not None else None,
                        net_forward_m=float(data.qpos[0] - x_start), duration_s=ticks * POLICY_DT)
