"""Drive two six-second courses with the exported actor in native CPU MuJoCo."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from d1_gpu_lab.policy_io import SCHEMA, digest, write_json
from d1_gpu_lab.contract_spec import ACTION_SCALE_PER_LEG


TICKS = 300
DT = .020


def command(k):
    # Hold still, ramp up, request 1.5 m/s for 3 s, ramp down, then park for 1 s.
    return float(np.interp(k, [0, 25, 75, 225, 250, TICKS], [0., 0., 1.5, 1.5, 0., 0.]))


def deployment_model(terrain):
    """Compile the test route with the vendor CPU CCD settings, recovered from the original MJCF."""
    import mujoco
    from d1_gpu_lab.assets import ROBOT_SHA, SCENE_SHA, model_ids, scene_xml, vendor_directory

    xml = ET.fromstring(scene_xml(terrain, seed=0))
    vendor = ET.parse(vendor_directory()/"robot.xml").find("option/flag")
    original = vendor.attrib if vendor is not None else {}
    flags = xml.find("option/flag")
    if flags is None:
        flags = ET.SubElement(xml.find("option"), "flag")
    ccd_bits = {"multiccd": mujoco.mjtDisableBit.mjDSBL_MULTICCD, "nativeccd": mujoco.mjtDisableBit.mjDSBL_NATIVECCD}
    for name in ccd_bits:
        if name in original:
            flags.set(name, original[name])
        else:
            flags.attrib.pop(name, None)
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    ids = model_ids(model)
    default_disabled = int(mujoco.MjOption().disableflags)
    disabled = int(model.opt.disableflags)
    actual = {name: not bool(disabled & int(bit)) for name, bit in ccd_bits.items()}
    for name, bit in ccd_bits.items():
        expected = original[name] == "enable" if name in original else not bool(default_disabled & int(bit))
        if actual[name] != expected:
            raise ValueError(f"native collision option {name} differs from original robot.xml")
    record = {"precision": str(model.qpos0.dtype), "mujoco_python_version": mujoco.__version__,
              "mujoco_native_version": mujoco.mj_versionString(), "backend": "native_cpu",
              "ccd_from": "vendor robot.xml, using native library defaults for omitted flags",
              "native_gjk_epa": actual["nativeccd"], "multipoint_ccd": actual["multiccd"],
              "disableflags": disabled, "enableflags": int(model.opt.enableflags),
              "solver": mujoco.mjtSolver(model.opt.solver).name, "integrator": mujoco.mjtIntegrator(model.opt.integrator).name,
              "friction_cone": mujoco.mjtCone(model.opt.cone).name, "impratio": float(model.opt.impratio),
              "timestep_s": float(model.opt.timestep), "ccd_iterations": int(model.opt.ccd_iterations),
              "ccd_tolerance": float(model.opt.ccd_tolerance), "robot_sha256": ROBOT_SHA, "scene_sha256": SCENE_SHA,
              "wheel_contact_geoms": [mujoco.mjtGeom(model.geom_type[g]).name for g in ids.wheel_geoms]}
    return model, record


def loaded_platform(model, data, ids):
    """Flag wheel support on the upper face, with at least 1 N normal load at a physics tick."""
    import mujoco

    active = np.zeros(4, dtype=bool)
    platforms = set(ids.platform_geoms)
    if not platforms:
        return active
    wheel_index = {int(g): i for i, g in enumerate(ids.wheel_geoms)}
    force = np.zeros(6)
    for j, c in enumerate(data.contact):
        g1, g2 = int(c.geom1), int(c.geom2)
        if g2 in wheel_index:
            g1, g2 = g2, g1
        if g1 not in wheel_index or g2 not in platforms or c.efc_address < 0:
            continue
        top = data.geom_xpos[g2, 2] + model.geom_size[g2, 2]
        if abs(c.frame[2]) < .7 or abs(c.pos[2]-top) > .006:
            continue
        mujoco.mj_contactForce(model, data, j, force)
        if force[0] > 1.0:
            active[wheel_index[g1]] = True
    return active


def episode(session, perceptive, terrain):
    import mujoco
    import torch

    from d1_gpu_lab.assets import STEP_END, STEP_START, cpu_contacts, cpu_rays, initial_qpos, model_ids
    from d1_gpu_lab.contract import ActionFIFO, DeployIO, actor_width, range_features, servo_torque

    model, native_settings = deployment_model(terrain)
    ids = model_ids(model)
    data = mujoco.MjData(model)
    if not math.isclose(model.opt.timestep, .002, abs_tol=1e-12):
        raise ValueError("CPU physics must run at 500 Hz")
    mujoco.mj_resetData(model, data)
    data.qpos[:] = initial_qpos(model)
    mujoco.mj_forward(model, data)
    imu = model.site("trunk_imu").id
    actor_io, fifo = DeployIO(1, "cpu", enable_perception=perceptive), ActionFIFO(1, "cpu", default_delay=1)
    first = torch.tensor([0])
    actor_io.reset(first)
    fifo.reset(first)
    def batch(a):
        return torch.from_numpy(np.array(a, dtype=np.float32, copy=True)).reshape(1, -1)

    top, cleared = np.zeros(4, dtype=bool), np.zeros(4, dtype=bool)
    first_top = [None]*4
    body_x, horizontal_speed, roll, pitch = [], [], [], []
    fwd, commands, nonwheel_steps = [], [], 0
    first_fall = None
    gyro = np.zeros(6, dtype=np.float64)
    xy0 = data.qpos[:2].copy()
    last_torque, max_torque = np.zeros(16), np.zeros(16)
    with torch.inference_mode():
        for k in range(TICKS):
            vx = command(k)
            # Only deployable measurements cross this boundary. The following metric calculations consume truth.
            # The vendor pelvis has rotated principal inertia axes. The gyroscope uses its named IMU site axes.
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, imu, gyro, 1)
            ray_height = valid = None
            if perceptive:
                ray_height, valid = range_features(batch(cpu_rays(model, data)))
            inputs = actor_io.observe(batch(gyro[:3]), batch(data.xquat[ids.base_body]), batch([vx, 0., 0.]),
                                      batch(data.qpos[7:]), batch(data.qvel[6:]), fifo.last_clipped,
                                      ray_height, valid)
            if inputs.shape != (1, actor_width(perceptive)) or not torch.isfinite(inputs).all():
                raise FloatingPointError(f"invalid CPU actor observation at {k}")
            action, = session.run(["nn_output"], {"actor_obs": inputs.numpy()})
            if action.shape != (1, 16) or not np.isfinite(action).all() or np.abs(action).max() > 1.+1e-7:
                raise FloatingPointError(f"invalid ONNX actor action at {k}")
            applied = fifo.push(torch.from_numpy(action))
            for j in range(10):
                if j % 2 == 0:
                    # Native double-precision measured angles/rates and the held 250 Hz torque.
                    q, dq = (torch.from_numpy(a).reshape(1, -1) for a in (data.qpos[7:], data.qvel[6:]))
                    tau = servo_torque(applied.to(q.dtype), q, dq)
                    last_torque = tau.numpy()[0].copy()
                    np.maximum(max_torque, np.abs(last_torque), out=max_torque)
                data.ctrl[:] = last_torque
                mujoco.mj_step(model, data)
                _, nonwheel, _ = cpu_contacts(model, data)
                nonwheel_steps += int(nonwheel)
                if terrain == "compound":
                    touching = loaded_platform(model, data, ids)
                    for i in np.flatnonzero(touching & ~top):
                        first_top[i] = (10*k+j)*float(model.opt.timestep)
                    top |= touching
                    cleared |= top & (data.geom_xpos[list(ids.wheel_geoms), 0] > STEP_END)
            # Synchronize sensor transforms with the final integrated endpoint before the next actor call.
            mujoco.mj_forward(model, data)
            r = data.xmat[ids.base_body].reshape(3, 3)
            fwd.append(float((r.T @ data.qvel[:3])[0]))
            commands.append(vx)
            body_x.append(float(data.qpos[0]))
            horizontal_speed.append(float(np.linalg.norm(data.qvel[:2])))
            roll.append(float(np.arctan2(r[2,1], r[2,2])))
            pitch.append(float(np.arctan2(-r[2,0], np.hypot(r[2,1], r[2,2]))))
            if first_fall is None and (r[2,2] < .5 or data.qpos[2] < .16):
                first_fall = k+1
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or abs(data.time-(k+1)*DT)>1e-7:
                raise FloatingPointError(f"nonfinite or auto-reset native state at {k}")
    body_x = np.asarray(body_x)
    tail = body_x[-26:]  # both endpoints of the last 25 intervals
    speed_magnitude = np.asarray(horizontal_speed)
    cruise = np.asarray(commands) == 1.5
    return {
        "terrain": terrain, "engine": "native_cpu_mujoco", "precision": str(data.qpos.dtype),
        "native_settings": native_settings,
        "mujoco_version": mujoco.__version__, "completed": True, "policy_ticks": TICKS, "physics_steps": TICKS*10,
        "servo_updates": TICKS*5, "duration_s": float(data.time), "commanded_cruise_m_s": 1.5,
        "policy_delay_ticks": 1, "sensor_delay_ticks": 2 if perceptive else None,
        "speed_mae_m_s": float(np.mean(np.abs(np.asarray(fwd)-commands))),
        "cruise_mean_measured_body_vx_m_s": float(np.mean(np.asarray(fwd)[cruise])),
        "last_half_second_peak_horizontal_m_s": float(speed_magnitude[-26:].max()),
        "last_half_second_mean_horizontal_m_s": float(speed_magnitude[-26:].mean()),
        "last_half_second_net_backtrack_m": float(max(0., tail[0]-tail[-1])),
        "last_half_second_max_backtrack_m": float((np.maximum.accumulate(tail)-tail).max()),
        "last_half_second_sum_reverse_dx_m": float(np.maximum(0., -np.diff(tail)).sum()),
        "max_abs_roll_deg": float(np.rad2deg(np.abs(roll)).max()),
        "max_abs_pitch_deg": float(np.rad2deg(np.abs(pitch)).max()),
        "min_x_m": float(body_x.min()), "max_x_m": float(body_x.max()),
        "final_displacement_xy_m": (data.qpos[:2]-xy0).tolist(), "first_fall_endpoint": first_fall,
        "nonwheel_ground_contact_physics_steps": nonwheel_steps, "peak_abs_torque_per_joint_nm": max_torque.tolist(),
        "step": {"start_x_m": STEP_START, "end_x_m": STEP_END, "height_m": .030,
                 "uphill_deg": 4., "wheel_order": ["FL", "FR", "RL", "RR"],
                 "loaded_top_by_wheel": top.tolist(), "first_loaded_top_s": first_top,
                 "past_exit_after_top_by_wheel": cleared.tolist(), "all_four_passed": bool(cleared.all())
                 } if terrain == "compound" else None,
    }


def evaluate(actor: Path, output: Path):
    import onnxruntime as ort
    import torch
    from d1_gpu_lab.contract import actor_width

    torch.set_num_threads(1)
    if output.exists():
        raise FileExistsError(output)
    checked = json.loads(actor.with_suffix(".verification.json").read_text())
    if checked["status"] != "PASS" or checked["onnx_sha256"] != digest(actor) or checked["samples"] != 64:
        raise ValueError("CPU evaluation requires the numerically verified exported actor")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(actor), sess_options=opts, providers=["CPUExecutionProvider"])
    props = session.get_modelmeta().custom_metadata_map
    if "d1.action_scale_per_leg" in props and tuple(json.loads(props["d1.action_scale_per_leg"])) != ACTION_SCALE_PER_LEG:
        raise ValueError("Use the hard-course evaluator for this actor's action scale")
    perceptive = json.loads(props["d1.enable_perception"])
    if props["d1.contract_sha256"] != digest(SCHEMA) or session.get_inputs()[0].shape != [1, actor_width(perceptive)]:
        raise ValueError("CPU observation builder and trained actor disagree")
    result = {"status": "PASS", "engine": "native_cpu_mujoco", "enable_perception": perceptive,
              "onnxruntime_version": ort.__version__, "onnx_providers": session.get_providers(),
              "bridge_criterion": "Both complete six-second trajectories, finite states and actions.",
              "onnx_sha256": digest(actor), "cases": [episode(session, perceptive, t) for t in ("flat", "compound")]}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    print(json.dumps(evaluate(args.actor, args.output), indent=2))
