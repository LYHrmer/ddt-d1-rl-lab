"""Compare deployable sensor packets and separate critic probes at identical poses."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from .assets import RAY_MAX, cpu_ground_samples, cpu_rays, cpu_wheel_clearance, initial_qpos, make_model
from .physics import GPUPhysics


def check():
    # Include flat approaches, slope faces and a sharp edge, with one deliberately upward-facing scan.
    states = [(x, angle) for x in (-.3, .58, 1.23, 1.81, 2.29, 2.76, 3.26) for angle in (-.08, .10)]
    states.append((.3, -1.45))
    m = make_model("compound", seed=42)
    d = mujoco.MjData(m)
    poses, velocities, beams, heights, gaps = [], [], [], [], []
    max_gyro_error = 0.
    imu = m.site("trunk_imu").id
    for i, (x, angle) in enumerate(states):
        q = initial_qpos(m)
        q[0], q[1], q[2] = x, .04*np.sin(i), q[2]+.08
        q[3:7] = (np.cos(angle/2), 0., np.sin(angle/2), 0.)
        v = np.zeros(22, dtype=np.float32)
        v[:6] = [.2, -.1, .3, .6, -.7, .9]
        d.qpos[:] = q.astype(np.float32)
        d.qvel[:] = v
        mujoco.mj_forward(m, d)
        omega = np.empty(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, imu, omega, 1)
        max_gyro_error = max(max_gyro_error, float(abs(omega[:3]-v[3:6]).max()))
        poses.append(d.qpos.copy())
        velocities.append(v)
        beams.append(cpu_rays(m, d))
        heights.append(cpu_ground_samples(m, d))
        gaps.append(cpu_wheel_clearance(m, d))
    gpu = GPUPhysics(len(states), "compound", seed=42)
    gpu.reset(torch.arange(len(states), device=gpu.device), qpos=np.stack(poses), qvel=np.stack(velocities))
    cpu_ranges = np.stack(beams)
    ranges = gpu.rays().cpu().numpy()
    native_mask, gpu_mask = cpu_ranges < RAY_MAX, ranges < RAY_MAX
    same_valid = native_mask & gpu_mask
    errors = dict(actor_range_max_m=float(np.abs(cpu_ranges[same_valid]-ranges[same_valid]).max()),
                  critic_height_max_m=float(np.abs(np.stack(heights)-gpu.ground_samples().cpu().numpy()).max()),
                  critic_clearance_max_m=float(np.abs(np.stack(gaps)-gpu.wheel_clearance().cpu().numpy()).max()))
    mismatches = int((native_mask != gpu_mask).sum())
    passed = mismatches == 0 and same_valid.any() and (~native_mask).any() and max(errors.values()) < .001
    return dict(passed=bool(passed and max_gyro_error < 1.e-6), poses=len(states), beams=int(ranges.size),
                valid_beams=int(same_valid.sum()), no_return_cpu=int((~native_mask).sum()),
                mask_mismatches=mismatches, geometry_tolerance_m=.001, **errors,
                gyro_coordinate_max_rad_s=max_gyro_error, physics_integrations=0, policy_updates=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        result = check()
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result))
    raise SystemExit(0 if result["passed"] else 2)
