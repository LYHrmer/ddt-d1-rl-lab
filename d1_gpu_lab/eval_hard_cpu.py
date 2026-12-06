"""Paired hard-course and lidar-blackout trials with native MuJoCo and ORT."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

from .assets import (HARD_EDGE, HARD_GAP_WIDTH, LANE_SPACING, ROBOT_SHA, SCENE_SHA, TerrainConfig,
                     cpu_depth_rays, initial_qpos, make_model, model_ids)
from .contract_spec import ACTION_SCALE_PER_LEG, PHYSICS_DT, POLICY_DT
from .eval_native_cpu import TICKS, command
from .map_geometry import DEPTH_DIRECTIONS, RAY_MAX
from .native_io import NativeDeployIO, NativeElevationMap, native_torque
from .policy_io import SCHEMA, action_scale_from_metadata, actor_input_width, digest, valid_deployment_digest, write_json


STARTS = (-.60, -.35, -.10, .15, .40)
# Scenario, lane, far-side surface section, leading x of that surface.
SCENES = (("flat", 0, None, None), ("step_80_mm", 3, 1, HARD_EDGE),
          ("step_110_mm", 6, 1, HARD_EDGE), ("step_140_mm", 9, 1, HARD_EDGE),
          ("drop_80_mm", 4, 1, HARD_EDGE), ("stairs_2x80_mm", 7, 2, HARD_EDGE+.55),
          ("gap_160_mm", 8, 2, HARD_EDGE+HARD_GAP_WIDTH))
RUBRIC = {"flat_cruise_min_m_s": 1.40, "flat_parking_peak_limit_m_s": .050, "flat_rollback_limit_m": .010,
          "cruise_s": [1.50, 4.50], "parking_s": [5.50, 6.00], "rollback_s": [5.00, 6.00],
          "lane_half_width_limit_m": .95, "tilt_limit_rad": .90,
          "minimum_far_side_normal_force_n": 1., "zero_nonwheel_contact": True,
          "cot": "sum(abs(torque * joint_rate)) over physics steps / (mass * gravity * net_forward_distance); unavailable below 0.10 m"}


def session_for(actor, expected_mode):
    check = json.loads(actor.with_suffix(".verification.json").read_text())
    cpp = check.get("cpp_ort") or {}
    if not (check["status"] == "PASS" and check["onnx_sha256"] == digest(actor) and check["samples"] == 64
            and check["python_ort_version"] == "1.23.2" and check["max_abs_error"] < 1e-5
            and cpp.get("sdk_version") == "1.10.0" and cpp.get("samples") == 64 and cpp["max_abs_error"] < 1e-5):
        raise ValueError(f"Both ORT checks must pass for {actor}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(actor), options, providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta().custom_metadata_map
    scale = action_scale_from_metadata(json.loads(meta["d1.action_scale_per_leg"]) if "d1.action_scale_per_leg" in meta
                                       else ACTION_SCALE_PER_LEG)
    inp, = session.get_inputs()
    output, = session.get_outputs()
    if (meta.get("d1.perception") != expected_mode or
            not valid_deployment_digest(expected_mode, meta["d1.contract_sha256"], scale) or
            meta["d1.proprio_contract_sha256"] != digest(SCHEMA) or
            scale != action_scale_from_metadata(check.get("action_scale_per_leg", ACTION_SCALE_PER_LEG)) or
            (inp.name, inp.shape, inp.type) != ("actor_obs", [1, actor_input_width(expected_mode)], "tensor(float)") or
            (output.name, output.shape, output.type) != ("nn_output", [1, 16], "tensor(float)")):
        raise ValueError("Hard-course evaluator and deployable actor contract disagree")
    return session, scale


def contact_tick(model, data, wheel_index, terrain, target, edge, loaded, force):
    illegal = False
    top = (data.geom_xpos[target, 2]+model.geom_size[target, 2]) if target is not None else None
    for i, item in enumerate(data.contact):
        if item.efc_address < 0:
            continue
        a, b = map(int, item.geom)
        if a in terrain:
            a, b = b, a
        if b not in terrain or a in terrain:
            continue
        w = wheel_index.get(a)
        if w is None:
            illegal = True
        elif target is not None and b == target and not loaded[w]:
            if abs(item.frame[2]) >= .7 and abs(item.pos[2]-top) <= .010 and data.geom_xpos[a, 0] >= edge:
                mj.mj_contactForce(model, data, i, force)
                loaded[w] = force[0] >= RUBRIC["minimum_far_side_normal_force_n"]
    return illegal


def episode(model, session, scene, x_start, *, perceptive, action_scale_per_leg=ACTION_SCALE_PER_LEG, blackout=False):
    name, lane, section, edge = scene
    action_scale = action_scale_per_leg * 4
    ids = model_ids(model)
    wheels = {g: i for i, g in enumerate(ids.wheel_geoms)}
    terrain = set(ids.terrain_geoms)
    target = model.geom(f"platform_hard_{lane}_{section}").id if section is not None else None
    data = mj.MjData(model)
    data.qpos[:] = initial_qpos(model, lane, x_start=x_start)
    data.mocap_pos[0, 1] = -LANE_SPACING*lane
    data.qpos[1] += data.mocap_pos[0, 1]
    mj.mj_forward(model, data)
    initial_state = hashlib.sha256(np.concatenate((data.qpos, data.qvel, data.mocap_pos.ravel())).tobytes()).hexdigest()
    io = NativeDeployIO()
    mapping = NativeElevationMap() if perceptive else None
    invalid_packet = np.full(len(DEPTH_DIRECTIONS), RAY_MAX, dtype=np.float32)
    loaded, force = np.zeros(4, dtype=bool), np.zeros(6)
    tilt_cos = math.cos(RUBRIC["tilt_limit_rad"])
    nonwheel, completed_steps, fall, drift, work = 0, 0, False, 0., 0.
    cruise, errors, parking = [], [], []
    rollback, parking_x = 0., None
    scans, valid_beams, observed_max = 0, 0, 0
    for tick in range(TICKS):
        # Refresh the endpoint poses consumed by rays and the body IMU.
        mj.mj_kinematics(model, data)
        imu_rotation = data.xmat[ids.base_body].reshape(3, 3)
        gravity = -imu_rotation[2, :]
        gyro, dq = data.qvel[3:6], data.qvel[6:]
        elevation = None
        if mapping is not None:
            packet = None
            if mapping.sample_due:
                packet = invalid_packet if blackout else cpu_depth_rays(model, data)
                scans += 1
                valid_beams += int(np.count_nonzero(packet < RAY_MAX))
            elevation = mapping.update(dq[3::4], gyro, gravity, packet)
            observed_max = max(observed_max, int(elevation[2].sum()))
            if blackout and (elevation[2].any() or elevation[0].any() or np.any(elevation[1] != 1.)):
                raise ValueError("The lidar blackout arm acquired map evidence")
        vx = command(tick)
        actor_input = io.observe(gyro, gravity, (vx, 0., 0.), data.qpos[7:], dq, elevation)
        if not np.isfinite(actor_input).all():
            break
        action, = session.run(["nn_output"], {"actor_obs": actor_input})
        if action.shape != (1, 16) or not np.isfinite(action).all() or np.abs(action).max() > 1.+1e-7:
            raise FloatingPointError(f"Invalid native actor action on {name} at tick {tick}")
        delayed = io.issue(action[0])
        if 75 <= tick < 225:
            forward = float(imu_rotation[:, 0] @ data.qvel[:3])
            cruise.append(forward)
            errors.append(abs(vx-forward))
        if tick == 250:
            parking_x = float(data.qpos[0])
        for substep in range(10):
            if substep % 2 == 0:
                data.ctrl[:] = native_torque(delayed, data.qpos[7:], data.qvel[6:], action_scale=action_scale)
            work += float(np.abs(data.ctrl*data.qvel[6:]).sum())*PHYSICS_DT
            mj.mj_step(model, data)
            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                break
            completed_steps += 1
            nonwheel += int(contact_tick(model, data, wheels, terrain, target, edge, loaded, force))
            drift = max(drift, float(abs(data.qpos[1])))
            fall |= (float(data.xmat[ids.base_body, 8]) < tilt_cos or data.qpos[2] < .10)
            if parking_x is not None:
                parking_x = max(parking_x, float(data.qpos[0]))
                rollback = max(rollback, parking_x-float(data.qpos[0]))
            if completed_steps >= 2750:
                parking.append(float(np.linalg.norm(data.qvel[:2])))
        if completed_steps != (tick+1)*10:
            break
    complete = completed_steps == TICKS*10
    warnings = int(sum(int(w.number) for w in data.warning))
    safe = complete and warnings == 0 and nonwheel == 0 and not fall and drift <= RUBRIC["lane_half_width_limit_m"]
    cruise_mean = float(np.mean(cruise)) if cruise else None
    parking_peak = max(parking, default=None)
    if name == "flat":
        passed = (safe and cruise_mean >= RUBRIC["flat_cruise_min_m_s"] and
                  parking_peak <= RUBRIC["flat_parking_peak_limit_m_s"] and rollback <= RUBRIC["flat_rollback_limit_m"])
    else:
        passed = safe and bool(loaded.all())
    forward_distance = float(data.qpos[0]-x_start) if complete else None
    cot = work/(float(model.body_mass.sum())*abs(float(model.opt.gravity[2]))*forward_distance) if (
        forward_distance is not None and forward_distance >= .10) else None
    return dict(terrain=name, lane=lane, x_start_m=x_start, initial_state_sha256=initial_state,
                passed=bool(passed), completed=complete, physics_steps=completed_steps, warnings=warnings,
                four_wheels_pass=bool(loaded.all()) if target is not None else None,
                wheels_far_side=loaded.tolist() if target is not None else None,
                fallen=bool(fall), nonwheel_contact_steps=nonwheel, cruise_mean_m_s=cruise_mean,
                cruise_mae_m_s=float(np.mean(errors)) if errors else None, max_abs_y_m=drift,
                parking_peak_m_s=parking_peak if name == "flat" else None,
                parking_rollback_m=rollback if name == "flat" else None, cot=cot, net_forward_m=forward_distance,
                lidar_scans=scans, lidar_valid_beams=valid_beams, map_max_observed_cells=observed_max)


def wilson(success, n):
    z = 1.959963984540054
    p = success/n
    centre = p + z*z/(2*n)
    radius = z*math.sqrt(p*(1.-p)/n + z*z/(4*n*n))
    scale = 1.+z*z/n
    return [max(0., (centre-radius)/scale), min(1., (centre+radius)/scale)]


def summarise(cases):
    def mean(name):
        values = [row[name] for row in cases if row[name] is not None]
        return float(np.mean(values)) if values else None

    successes, n = sum(row["passed"] for row in cases), len(cases)
    wheel_flags = [row["four_wheels_pass"] for row in cases if row["four_wheels_pass"] is not None]
    wheels = sum(wheel_flags) if wheel_flags else None
    return dict(passes=successes, total=n, wilson95=wilson(successes, n), four_wheel_passes=wheels,
                four_wheel_rate=wheels/len(wheel_flags) if wheel_flags else None,
                nonwheel_contact_steps=sum(row["nonwheel_contact_steps"] for row in cases),
                incomplete=sum(not row["completed"] for row in cases),
                mean_cruise_mae_m_s=mean("cruise_mae_m_s"), mean_cruise_speed_m_s=mean("cruise_mean_m_s"),
                max_parking_peak_m_s=max((r["parking_peak_m_s"] for r in cases if r["parking_peak_m_s"] is not None), default=None),
                max_parking_rollback_m=max((r["parking_rollback_m"] for r in cases if r["parking_rollback_m"] is not None), default=None),
                max_abs_y_m=max(r["max_abs_y_m"] for r in cases), mean_cot=mean("cot"))


def evaluate(output, perceptive_actor, *, blind_actor=None, smoke=False):
    if not os.environ.get("D1_MJCF_DIR"):
        raise ValueError("Set D1_MJCF_DIR to the verified vendor assets")
    if mj.__version__ != "3.12.0" or ort.__version__ != "1.23.2":
        raise ValueError("Native evaluation requires MuJoCo 3.12.0 and Python ORT 1.23.2")
    if output.exists():
        raise FileExistsError(output)
    model = make_model(TerrainConfig("hard_course", seed=42, course_anchor=True))
    if model.qpos0.dtype != np.float64 or not math.isclose(model.opt.timestep, PHYSICS_DT):
        raise ValueError("Expected native float64 and a 500 Hz physics clock")
    runtime = dict(backend="native_cpu", mujoco_version=mj.__version__, precision="float64", ort_version=ort.__version__,
                   robot_sha256=ROBOT_SHA, scene_sha256=SCENE_SHA, physics_dt_s=PHYSICS_DT, policy_dt_s=POLICY_DT)
    perceptive, scale = session_for(perceptive_actor, "ame2_map")
    runtime["action_scale_per_leg"] = scale
    if smoke:
        cases = [episode(model, perceptive, scene, 0., perceptive=True, action_scale_per_leg=scale)
                 for scene in (SCENES[0], SCENES[2])]
        result = dict(status="PASS" if all(c["completed"] and c["warnings"] == 0 and c["lidar_valid_beams"] > 0
                                          for c in cases) else "FAIL",
                      runtime=runtime, onnx_sha256=digest(perceptive_actor), cases=cases, scope="smoke")
    else:
        blind, blind_scale = session_for(blind_actor, "blind")
        if blind_scale != scale:
            raise ValueError("The paired hard-course arms require the same action scale")
        arms = (("blind", blind, False, False), ("ame2_map", perceptive, True, False),
                ("blackout", perceptive, True, True))
        metrics = {arm: {} for arm, *_ in arms}
        trajectories = {arm: [] for arm, *_ in arms}
        for scene in SCENES:
            rows = {arm: [] for arm, *_ in arms}
            for x_start in STARTS:
                hashes = set()
                for arm, session, uses_map, blackout in arms:
                    row = episode(model, session, scene, x_start, perceptive=uses_map, blackout=blackout,
                                  action_scale_per_leg=scale)
                    rows[arm].append(row)
                    hashes.add(row["initial_state_sha256"])
                if len(hashes) != 1:
                    raise ValueError("Paired initial conditions differ")
            for arm in rows:
                trajectories[arm].extend(rows[arm])
                metrics[arm][scene[0]] = summarise(rows[arm])
            print(f"{scene[0]}: " + ", ".join(f"{arm} {metrics[arm][scene[0]]['passes']}/5" for arm in rows), flush=True)
        result = dict(status="COMPLETE", runtime=runtime, seed=42, starts_m=list(STARTS), rubric=RUBRIC,
                      arm_onnx_sha256={"blind": digest(blind_actor), "ame2_map": digest(perceptive_actor),
                                       "blackout": digest(perceptive_actor)},
                      paired_trials_per_arm=len(SCENES)*len(STARTS), metrics=metrics, trajectories=trajectories)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True, help="Numerically verified AME-2 ONNX actor")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--blind-actor", type=Path, help="Numerically verified paired blind ONNX actor")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.output, args.actor, blind_actor=args.blind_actor, smoke=args.smoke)
    print(f"{result['status']} {args.output}", flush=True)
    raise SystemExit(0 if result["status"] in ("PASS", "COMPLETE") else 2)
