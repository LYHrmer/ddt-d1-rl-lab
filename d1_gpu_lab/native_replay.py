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


def record_replay(model, session, scale, scene, x_start, *, perceptive, blackout=False, ticks=TICKS, command_at=command,
                  capture_frames=True, extra_delay_ticks=0, transform_ranges=None, torque_scale=1., force_at=None,
                  observe_step=None):
    """Capture native replay. An optional read-only observer sees each step's endpoint and held inputs."""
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
    if mapping is not None:
        # Delay already projected returns so wheel and IMU motion still compensates every queued packet.
        mapping.pending.extend([None] * extra_delay_ticks)
    missing = np.full(len(DEPTH_DIRECTIONS), RAY_MAX, dtype=np.float32)
    loaded, force = np.zeros(4, dtype=bool), np.zeros(6)
    nonwheel, completed_steps, fallen, drift = 0, 0, False, 0.
    tilt_cos = math.cos(RUBRIC["tilt_limit_rad"])
    frames, cruise, errors, park = [], [], [], []
    rollback, park_x = 0., None
    action_scale = scale * 4
    elevation = None
    scans, valid_beams, observed_max = 0, 0, 0
    for tick in range(ticks + 1):
        mj.mj_kinematics(model, data)
        rotation = data.xmat[ids.base_body].reshape(3, 3)
        gyro, joints, rates = data.qvel[3:6], data.qpos[7:], data.qvel[6:]
        gravity = -rotation[2, :]
        scan = None
        if mapping is not None and tick < ticks:
            if mapping.sample_due:
                scan = missing if blackout else cpu_depth_rays(model, data)
                if transform_ranges is not None:
                    scan = transform_ranges(scan)
                scans += 1
                valid_beams += int(np.count_nonzero(scan < RAY_MAX))
            elevation = mapping.update(rates[3::4], gyro, gravity, scan)
            observed_max = max(observed_max, int(elevation[2].sum()))
        vx = command_at(tick)
        speed = float(rotation[:, 0] @ data.qvel[:3])
        if capture_frames:
            frames.append(ReplayFrame(data.qpos.copy(), data.qvel.copy(), vx, io.last_clipped.copy(),
                                      scan, elevation, speed, nonwheel, tuple(bool(v) for v in loaded), bool(fallen)))
        if tick == ticks:
            break
        packed = io.observe(gyro, gravity, (vx, 0., 0.), joints, rates, elevation)
        if not np.isfinite(packed).all():
            if capture_frames:
                raise FloatingPointError(f"Nonfinite native observation at tick {tick}")
            break
        (action,) = session.run(["nn_output"], {"actor_obs": packed})
        if action.shape != (1, 16) or not np.isfinite(action).all() or np.abs(action).max() > 1. + 1e-7:
            if capture_frames:
                raise FloatingPointError(f"Invalid native action at tick {tick}")
            break
        delayed = io.issue(action[0])
        if 75 <= tick < 225:
            cruise.append(speed)
            errors.append(abs(vx - speed))
        if tick == 250:
            park_x = float(data.qpos[0])
        for substep in range(10):
            if substep % 2 == 0:
                data.ctrl[:] = torque_scale * native_torque(delayed, data.qpos[7:], data.qvel[6:],
                                                          action_scale=action_scale)
            if force_at is not None:
                data.xfrc_applied[ids.base_body, :3] = force_at(completed_steps)
            mj.mj_step(model, data)
            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                if capture_frames:
                    raise FloatingPointError(f"Nonfinite native state at tick {tick}, substep {substep}")
                break
            completed_steps += 1
            nonwheel += int(contact_tick(model, data, wheels, terrain, target, edge, loaded, force))
            drift = max(drift, float(abs(data.qpos[1])))
            fallen |= data.xmat[ids.base_body, 8] < tilt_cos or data.qpos[2] < .10
            if park_x is not None:
                park_x = max(park_x, float(data.qpos[0]))
                rollback = max(rollback, park_x - float(data.qpos[0]))
            if completed_steps >= 2750:
                park.append(float(np.linalg.norm(data.qvel[:2])))
            if observe_step is not None:
                observe_step(completed_steps, vx, delayed, data)
        if completed_steps != (tick + 1) * 10:
            break
    warnings = sum(int(w.number) for w in data.warning)
    if warnings and capture_frames:
        raise ValueError("Native replay produced a MuJoCo warning")
    completed = completed_steps == ticks * 10
    return frames, dict(initial_state_sha256=initial_state, physics_steps=completed_steps, fallen=bool(fallen),
                        completed=completed, warnings=warnings, max_abs_y_m=drift,
                        nonwheel_contact_steps=nonwheel, wheels_far_side=loaded.tolist() if target is not None else None,
                        cruise_mean_m_s=float(np.mean(cruise)) if cruise else None, lidar_scans=scans,
                        lidar_valid_beams=valid_beams, map_max_observed_cells=observed_max,
                        cruise_mae_m_s=float(np.mean(errors)) if errors else None,
                        parking_peak_m_s=max(park, default=None), parking_rollback_m=rollback if park_x is not None else None,
                        net_forward_m=float(data.qpos[0] - x_start) if completed else None,
                        duration_s=completed_steps * POLICY_DT / 10)
