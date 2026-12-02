"""Native double vs Warp single precision on the same D1 cylinder-wheel model."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import warp as wp

from .assets import JOINTS, cpu_contacts, initial_qpos, make_model, model_ids
from .contract import ACTION_SCALE, DEFAULT_Q, KD, KP, TORQUE_LIMIT, ActionFIFO, servo_torque
from .physics import GPUPhysics


def native_torque(a, q, v):
    pos = np.asarray(DEFAULT_Q) + a * ACTION_SCALE
    vel = np.zeros(16)
    vel[3::4] = a[3::4]*20.
    return np.clip(KP*(pos-q) + KD*(vel-v), -np.array(TORQUE_LIMIT), TORQUE_LIMIT)


def perturb(tick):
    if tick < 50:
        return np.zeros(16)
    phase = 2*np.pi*(tick-50)/50.
    u = np.zeros((4, 4))
    for i in range(4):
        u[i] = [.04*np.sin(phase), .06*np.sin(phase+i*.35), -.05*np.sin(phase+i*.35),
                .08*np.sin(phase+.18*i)]
    return u.ravel()


def statistics(delta):
    d = np.asarray(delta, dtype=np.float64)
    mse = np.mean(d*d)
    return dict(max_abs=float(abs(d).max()), mse=float(mse), rmse=float(np.sqrt(mse)))


def longest(flags):
    starts, ends = np.flatnonzero(np.diff(np.r_[False, flags, False])).reshape(-1, 2).T
    return int(max(ends-starts, default=0))


def signed_motors(model, data, gpu, initial):
    maximum = 0.
    ids = torch.tensor([0], device=gpu.device)
    gpu.reset(ids, initial[None])
    for j in range(16):
        for sign in (-1., 1.):
            a = np.zeros(16)
            a[j] = .05 * sign
            a_gpu = torch.tensor(a[None], dtype=torch.float32, device=gpu.device)
            cpu_force = native_torque(a, data.qpos[7:], data.qvel[6:])
            gpu_force = servo_torque(a_gpu, gpu.qpos[:, 7:], gpu.qvel[:, 6:])
            data.ctrl[:] = cpu_force
            mj.mj_forward(model, data)
            torch.cuda.synchronize(gpu.device)
            gpu.ctrl.copy_(gpu_force)
            torch.cuda.synchronize(gpu.device)
            with wp.ScopedStream(gpu.stream):
                gpu.sim.forward()
            torch.cuda.synchronize(gpu.device)
            actual = wp.to_torch(gpu.data.qfrc_actuator)[0, 6:].cpu().numpy()
            np.testing.assert_allclose(actual, data.qfrc_actuator[6:], atol=2e-5, rtol=0.)
            if sign*actual[j] <= 0 or abs(np.delete(actual,j)).max() > 2e-5:
                raise ValueError(f"Wrong native motor or sign at {JOINTS[j]}")
            maximum = max(maximum, float(abs(actual-data.qfrc_actuator[6:]).max()))
    return dict(joints=16, positive_and_negative=32, max_generalized_force_error_nm=maximum)


@torch.inference_mode()
def run(initial="preload"):
    gpu = GPUPhysics(1, "flat")
    model = make_model("flat")
    ids = model_ids(model)
    data = mj.MjData(model)
    neutral = initial_qpos(model).astype(np.float32).astype(np.float64)
    init = neutral.copy()
    if initial == "preload":
        # Symmetric four-contact static balance for the unchanged nominal PD target under full gravity.
        # Round ONCE before either engine starts; these are coordinates, not new servo targets.
        init = np.array([0.,0.,.39897763063973507,.9956275655131834,0.,.09341172726318533,0.,
                         *([0.,1.1830503593170814,-1.7996949422554145,0.]*2),
                         *([0.,.8153652412348229,-1.558714510672862,0.]*2)], np.float32).astype(np.float64)
    zero = np.zeros(22)
    data.qpos[:] = neutral
    data.qvel[:] = zero
    mj.mj_forward(model, data)
    np.testing.assert_array_equal(model.geom_type[list(ids.wheel_geoms)],
                                  np.full(4, int(mj.mjtGeom.mjGEOM_CYLINDER)))
    for attr in ("geom_type", "geom_size", "geom_margin", "geom_friction", "geom_condim", "dof_damping"):
        np.testing.assert_array_equal(getattr(model, attr), getattr(gpu.cpu_model, attr))
    settings = {}
    for f in ("integrator","solver","cone","impratio","timestep","iterations"):
        v = getattr(model.opt, f)
        if v != getattr(gpu.cpu_model.opt, f):
            raise ValueError(f"Native and uploaded settings disagree at {f}")
        settings[f] = float(v)
    settings["disableflags_cpu"] = int(model.opt.disableflags)
    settings["disableflags_gpu_upload"] = int(gpu.cpu_model.opt.disableflags)
    if (settings["disableflags_cpu"] ^ settings["disableflags_gpu_upload"]) & ~int(mj.mjtDisableBit.mjDSBL_NATIVECCD):
        raise ValueError("Unexpected difference between the collision configurations")
    motors = signed_motors(model, data, gpu, neutral)
    mj.mj_resetData(model, data)
    data.qpos[:] = init
    mj.mj_forward(model, data)
    gpu.reset(torch.tensor([0], device=gpu.device), init[None], zero[None])
    np.testing.assert_array_equal(gpu.qpos[0].cpu().numpy(), data.qpos)
    fifo = ActionFIFO(1, gpu.device, default_delay=1)
    previous = np.zeros(16)
    cpu_pos, gp_pos, cpu_vel, gp_vel = [], [], [], []
    cpu_flags, gp_flags, cpu_contact_n = [], [], []
    min_dist, illegal, max_constraints = 0., False, 0
    for k in range(100):
        action = perturb(k).astype(np.float32)
        executed = fifo.push(torch.from_numpy(action).to(gpu.device)[None])
        np.testing.assert_array_equal(executed[0].cpu().numpy(), previous)
        for _ in range(5):
            data.ctrl[:] = native_torque(previous, data.qpos[7:], data.qvel[6:])
            tau = servo_torque(executed, gpu.qpos[:, 7:], gpu.qvel[:, 6:])
            for _ in range(2):
                mj.mj_step(model, data)
                gpu.step(tau, substeps=1)
                native, bad, depth = cpu_contacts(model, data)
                flags, gpu_bad, _ = gpu.contacts()
                cpu_flags.append(native)
                gp_flags.append(flags[0].cpu().numpy().copy())
                illegal = illegal or bad or bool(gpu_bad[0])
                min_dist = min(min_dist, depth)
                cpu_contact_n.append(data.ncon)
                max_constraints = max(max_constraints, data.nefc)
        previous = action.astype(float)
        cpu_pos.append(data.qpos.copy())
        gp_pos.append(gpu.qpos[0].cpu().numpy().copy())
        cpu_vel.append(data.qvel.copy())
        gp_vel.append(gpu.qvel[0].cpu().numpy().copy())
    q, g, v, w = map(np.asarray, (cpu_pos, gp_pos, cpu_vel, gp_vel))
    g[:, 3:7] *= np.where((q[:, 3:7]*g[:, 3:7]).sum(axis=1) < 0., -1., 1.)[:, None]
    pos, vel = g-q, w-v
    a, b = np.asarray(cpu_flags), np.asarray(gp_flags)
    wheels = []
    for j, name in enumerate(("FL","FR","RL","RR")):
        diff = a[:, j] != b[:, j]
        wheels.append(dict(wheel=name, cpu_contact_substeps=int(a[:,j].sum()),
                           gpu_contact_substeps=int(b[:,j].sum()), mismatches=int(diff.sum()),
                           longest_substeps=longest(diff), **statistics(diff)))
    stats = dict(qpos=statistics(pos), qvel=statistics(vel), base_xyz_m=statistics(pos[:,:3]),
                 height_m=statistics(pos[:,2]), quaternion=statistics(pos[:,3:7]),
                 leg_q_rad=statistics(np.delete(pos[:,7:], [3,7,11,15], axis=1)),
                 wheel_q_rad=statistics(pos[:,10::4]), wheel_dq_rad_s=statistics(vel[:,9::4]))
    gpu_diag = gpu.diagnostics()
    heights = [float(min(q[:,2].min(),g[:,2].min())), float(max(q[:,2].max(),g[:,2].max()))]
    native_warnings = [int(s.number) for s in data.warning]
    checks = dict(qpos=stats["qpos"]["max_abs"] <= .15 and stats["qpos"]["rmse"] <= .035,
                  qvel=stats["qvel"]["max_abs"] <= 2 and stats["qvel"]["rmse"] <= .30,
                  base=stats["height_m"]["max_abs"] <= .010 and stats["height_m"]["rmse"] <= .005
                       and heights[0] >= .20 and heights[1] <= .75,
                  contact=all(row["mse"] <= .05 and row["longest_substeps"] <= 10 and
                              min(row["cpu_contact_substeps"], row["gpu_contact_substeps"]) > 0 for row in wheels),
                  safety=not illegal and min(min_dist,gpu_diag["min_contact_dist_m"]) >= -.012,
                  buffers=not (any(native_warnings) or gpu_diag["overflow"])
                          and gpu_diag["ncon_peak"] < gpu_diag["ncon_capacity"] and gpu_diag["nj_peak"] < gpu_diag["nj_capacity"],
                  finite=bool(np.isfinite(pos).all() and np.isfinite(vel).all() and not gpu_diag["nonfinite"]))
    return dict(passed=all(checks.values()), checks=checks, initial=initial, initial_qpos=init.tolist(),
                policy_steps=100, servo_updates=500, physics_steps=1000,
                torque_direction=motors, settings=settings, errors=stats, wheel_contact=wheels, gpu=gpu_diag,
                native=dict(warning_counts=native_warnings,ncon_peak=max(cpu_contact_n),nj_peak=max_constraints,
                            min_contact_dist_m=min_dist), base_height_range_m=heights, any_nonwheel_contact=illegal,
                phases={name:dict(qpos=statistics(pos[z]),qvel=statistics(vel[z]))
                        for name,z in (("zero",slice(0,50)),("sine",slice(50,100)))})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--initial", choices=("neutral","preload"), default="preload")
    args = p.parse_args()
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    result = run(args.initial)
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["checks"]))
    raise SystemExit(0 if result["passed"] else 2)
