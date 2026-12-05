"""Bounded Phase A gates. No policy or learning loop is used by any gate."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from xml.etree import ElementTree


SCENES = ((6, "step_110_mm"), (4, "drop_80_mm"), (8, "gap_160_mm"))
MAP_TICKS, PHYSICS_STEPS = 25, 100
SEED = 43
NATIVE_PYTHON = "/usr/bin/python3"
RANGE_TOLERANCE_M = .001
WHEEL_DEPTH_LIMIT_M = -.020
BOARD_LIMIT_BYTES = 2_500_000_000


def save(path, result):
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def gate_a1():
    with TemporaryDirectory(prefix="d1-phase-a-pytest-") as temp:
        receipt = Path(temp)/"report.xml"
        code = subprocess.run([sys.executable, "-B", "-m", "pytest", "d1_gpu_lab/tests", "-q",
                               "--junitxml", str(receipt)]).returncode
        suites = ElementTree.parse(receipt).getroot().findall("testsuite") if receipt.is_file() else []
    counts = {key: sum(int(s.attrib.get(key, 0)) for s in suites)
              for key in ("tests", "failures", "errors", "skipped")}
    counts["passed_tests"] = counts["tests"] - sum(counts[k] for k in ("failures", "errors", "skipped"))
    return dict(passed=code == 0 and counts["passed_tests"] > 0 and counts["skipped"] == 0,
                exit_code=code, **counts)


def native_reset(model, data, lane, pose, velocity=None):
    import mujoco as mj

    from .assets import LANE_SPACING

    mj.mj_resetData(model, data)
    data.qpos[:] = pose
    shift = -LANE_SPACING*lane
    data.qpos[1] += shift
    data.mocap_pos[0, 1] = shift
    if velocity is not None:
        data.qvel[:] = velocity
    mj.mj_forward(model, data)


def native_depth(model):
    import mujoco as mj
    import numpy as np
    import torch

    from .assets import cpu_critic_elevation, cpu_depth_rays, initial_qpos, model_ids
    from .contract import inverse_rotate
    from .perception_map import SAMPLE_TICKS, WHEEL_RADIUS, LocalElevationMap

    wheels_idx = list(model_ids(model).wheel_geoms)

    def trace(lane):
        data = mj.MjData(model)
        pose = initial_qpos(model, lane)
        local = LocalElevationMap(1)
        ranges, truth, poses, maps, heights, wheels, gyro, gravity = [], [], [], [], [], [], [], []
        support_height = []
        for tick in range(MAP_TICKS):
            # Identical prescribed captures in both engines. IMU/encoder values
            # are simulated from motion here, upstream of the sensor-only map.
            phase = .29*tick
            pose[0] = 1.593 + .023*tick
            angles = np.array([.019*np.sin(phase), .027*np.cos(phase), .031*np.sin(phase)])
            mj.mju_euler2Quat(pose[3:7], angles, "xyz")
            quat = torch.tensor(pose[None, 3:7].copy(), dtype=torch.float32)
            down = torch.tensor([0., 0., -1.])
            g = inverse_rotate(quat, down)
            height_axis = -g
            omega = (.031*.29/.02*np.cos(phase))*height_axis
            w = torch.full((1, 4), .023/(.02*WHEEL_RADIUS))
            packet = None
            if tick % SAMPLE_TICKS == 0:
                pose[7:10] = [-.779, -.215, -.948] if tick == 10 else [0., .8, -1.5]
                poses.append(pose.astype(np.float32))
                native_reset(model, data, lane, poses[-1])
                depth = cpu_depth_rays(model, data)
                ranges.append(depth)
                truth.append(cpu_critic_elevation(model, data))
                support_height.append(float(data.qpos[2] - data.geom_xpos[wheels_idx, 2].mean() + WHEEL_RADIUS))
                packet = torch.tensor(depth[None], dtype=torch.float32)
            features = local.update(w, omega, g, packet)
            wheels.append(w[0].numpy())
            gyro.append(omega[0].numpy())
            gravity.append(g[0].numpy())
            maps.append(features[0].numpy())
            heights.append(torch.where(local.observed[0], local.height[0], 0.).numpy())
        return dict(rays=ranges, truth=truth, poses=poses, maps=maps, heights=heights,
                    support_height=support_height, wheels=wheels, gyro=gyro, gravity=gravity)

    traces = [trace(lane) for lane, _ in SCENES]
    return {key: np.stack([row[key] for row in traces], axis=1) for key in traces[0]}


def physical_action(tick):
    import numpy as np

    # Start with the FIFO's zero action, then hold the 1 m/s wheel reference.
    action = np.zeros(16, dtype=np.float32)
    if tick >= 10:
        action[3::4] = 1./(20.*.087)
    return action


def native_physics(model):
    import mujoco as mj
    import numpy as np
    import torch

    from .assets import HARD_EDGE, cpu_contacts, initial_qpos, model_ids
    from .contract import servo_torque

    ids = model_ids(model)

    def trace(lane):
        data = mj.MjData(model)
        qpos = initial_qpos(model, lane)
        native_reset(model, data, lane, qpos)
        front = data.geom_xpos[ids.wheel_geoms[0], 0]
        # Place both front cylinders close enough to meet the feature in the
        # 200 ms window without teleporting them into the vertical riser.
        qpos[0] = HARD_EDGE - front - (.100 if lane == 6 else .060)
        qvel = np.zeros(model.nv)
        qvel[0], qvel[9::4] = 1., 1./.087
        qpos, qvel = qpos.astype(np.float32), qvel.astype(np.float32)
        native_reset(model, data, lane, qpos, qvel)
        state, velocities, active, road_pairs = [], [], [], set()
        minimum, nonwheel = 0., False
        for tick in range(PHYSICS_STEPS):
            if tick % 2 == 0:
                data.ctrl[:] = servo_torque(torch.from_numpy(physical_action(tick)),
                                            torch.from_numpy(data.qpos[7:]), torch.from_numpy(data.qvel[6:])).numpy()
            mj.mj_step(model, data)
            flags, illegal, _ = cpu_contacts(model, data)
            for contact in data.contact:
                a, b = map(int, contact.geom)
                if a in ids.terrain_geoms:
                    a, b = b, a
                if a in ids.wheel_geoms and b in ids.terrain_geoms and contact.efc_address >= 0:
                    minimum = min(minimum, float(contact.dist))
                    road_pairs.add(b)
            nonwheel |= illegal
            state.append(data.qpos.copy())
            velocities.append(data.qvel.copy())
            active.append(flags)
        return dict(qpos0=qpos, qvel0=qvel, qpos=state, qvel=velocities, active=active,
                    warnings=[w.number for w in data.warning], wheel_min=minimum, nonwheel=nonwheel,
                    road_pairs=[int(i) in road_pairs for i in ids.terrain_geoms])

    traces = [trace(lane) for lane, _ in SCENES]
    return {key: np.asarray([row[key] for row in traces]) for key in traces[0]}


def native_worker(gate, output):
    import mujoco as mj
    import numpy as np
    import torch

    from .assets import TerrainConfig, make_model

    if mj.__version__ != "3.12.0":
        raise RuntimeError(f"Native parity requires MuJoCo 3.12.0, found {mj.__version__}")
    torch.set_num_threads(1)
    model = make_model(TerrainConfig("hard_course", seed=SEED, course_anchor=True))
    result = native_depth(model) if gate == "a2" else native_physics(model)
    np.savez(output, native_version=mj.__version__, **result)


def read_native(gate):
    import numpy as np

    with TemporaryDirectory(prefix="d1-phase-a-native-") as temp:
        path = Path(temp)/"native.npz"
        worker = subprocess.run([NATIVE_PYTHON, "-B", "-m", "d1_gpu_lab.phase_a_checks", gate,
                                 "--native-worker", str(path)], stderr=subprocess.PIPE, text=True)
        if worker.stderr:
            sys.stderr.write(worker.stderr)
        if worker.returncode:
            diagnostic = next(iter(reversed(worker.stderr.splitlines())), "no diagnostic on stderr")
            raise RuntimeError(f"Native worker exited {worker.returncode}: {diagnostic}")
        with np.load(path, allow_pickle=False) as result:
            return dict(result)


def gate_a2():
    import mujoco_warp as mjw
    import numpy as np
    import torch

    from .perception_map import RAY_MAX, SAMPLE_TICKS, WHEEL_RADIUS, LocalElevationMap
    from .physics import GPUPhysics

    native = read_native("a2")
    gpu = GPUPhysics(len(SCENES), "hard_course", seed=SEED)
    device = gpu.device
    ids = torch.arange(len(SCENES), device=device)
    map_gpu = LocalElevationMap(len(SCENES), device=device)
    sensor = [torch.as_tensor(native[key], device=device) for key in ("wheels", "gyro", "gravity")]
    rays, grids, heights, truth, support = [], [], [], [], []
    for tick in range(MAP_TICKS):
        packet = None
        if tick % SAMPLE_TICKS == 0:
            gpu.reset(ids, qpos=native["poses"][tick//SAMPLE_TICKS], lanes=[lane for lane, _ in SCENES])
            packet = gpu.depth_rays()
            rays.append(packet.cpu().numpy())
            truth.append(gpu.critic_elevation().cpu().numpy())
            support.append((gpu.qpos[:, 2] - gpu.wheel_center_heights().mean(dim=-1) + WHEEL_RADIUS).cpu().numpy())
        grids.append(map_gpu.update(*(signals[tick] for signals in sensor), packet).cpu().numpy())
        heights.append(torch.where(map_gpu.observed, map_gpu.height, 0.).cpu().numpy())

    rays, grids, heights, truth, support = (np.stack(values, axis=1) for values in (rays, grids, heights, truth, support))
    rows = {}
    for i, (lane, name) in enumerate(SCENES):
        valid = native["rays"][:, i] < RAY_MAX
        obs = native["maps"][:, i, 2] == 1.
        ray_error = float(np.abs(native["rays"][:, i]-rays[i]).max())
        height_error = float(np.abs(native["heights"][:, i]-heights[i]).max())
        uncertainty_error = float(np.abs(native["maps"][:, i, 1]-grids[i, :, 1]).max())
        mask_delta = int(np.count_nonzero(valid != (rays[i] < RAY_MAX)))
        obs_delta = int(np.count_nonzero(obs != (grids[i, :, 2] == 1.)))
        truth_error = float(np.abs(native["truth"][:, i]-truth[i]).max())
        support_error = float(np.abs(native["support_height"][:, i]-support[i]).max())
        final_cells = int(obs[-1].sum())
        relief = float(np.ptp(native["truth"][:, i], axis=(1, 2)).max())
        passed = (max(ray_error, height_error, truth_error, support_error) < RANGE_TOLERANCE_M and
                  mask_delta == obs_delta == 0 and final_cells > 0 and
                  bool(valid.any(axis=1).all()) and relief >= .079)
        rows[name] = dict(lane=lane, passed=passed, ray_max_abs_error_m=ray_error,
                          map_max_abs_height_error_m=height_error, ray_mask_mismatches=mask_delta,
                          map_mask_mismatches=obs_delta, map_uncertainty_max_abs_error=uncertainty_error,
                          critic_max_abs_error_m=truth_error, wheel_support_max_abs_error_m=support_error,
                          critic_observed_relief_m=relief, final_observed_cells=final_cells,
                          valid_rays_each_scan=valid.sum(axis=1).tolist())
    return dict(passed=all(r["passed"] for r in rows.values()), scenes=rows, rolled_ticks=MAP_TICKS,
                rays_per_scan=66, scans_per_scene=len(native["rays"]), engine_cpu=native["native_version"].item(),
                engine_gpu=mjw.__version__, tolerance_m=RANGE_TOLERANCE_M)


def convex_contact_residual(gpu, sizes, labels):
    """How far a reported wheel/box depth is below its geometric lower bound."""
    import torch
    import warp as wp

    data, contact = gpu.data, gpu.data.contact
    pair = wp.to_torch(contact.geom).long().clamp(0, len(labels)-1)
    a, b = pair.unbind(-1)
    active = ((torch.arange(len(pair), device=gpu.device) < wp.to_torch(data.nacon)[0]) &
              (wp.to_torch(contact.efc_address)[:, 0] >= 0) & (labels[a]*labels[b] == 2))
    wheel = torch.where(labels[a] == 1, a, b)
    road = torch.where(labels[a] == 2, a, b)
    position = wp.to_torch(data.geom_xpos)[0]
    rotation = wp.to_torch(data.geom_xmat)[0]
    world_to_road = rotation[road].transpose(1, 2)
    local_centre = (world_to_road @ (position[wheel]-position[road]).unsqueeze(-1)).squeeze(-1)
    local_axle = (world_to_road @ rotation[wheel, :, 2:3]).squeeze(-1).abs().clamp_max(1.)
    extent = sizes[wheel, 1:2]*local_axle + sizes[wheel, :1]*(1.-local_axle.square()).sqrt()
    gaps = local_centre.abs() - extent - sizes[road]
    bound = torch.maximum(gaps[:, 0], gaps[:, 2])
    check = active & (gaps[:, 1] < -.01)
    residual = torch.where(check, bound-wp.to_torch(contact.dist), 0.).clamp_min(0.)
    return residual.max(), (residual > .00020).sum(), check.sum()


def gate_a3():
    import mujoco_warp as mjw
    import numpy as np
    import torch

    from .contract import servo_torque
    from .physics import GPUPhysics

    native = read_native("a3")
    gpu = GPUPhysics(1, "hard_course", seed=SEED)
    ids = torch.zeros(1, dtype=torch.long, device=gpu.device)
    sizes = torch.as_tensor(gpu.cpu_model.geom_size, dtype=torch.float32, device=gpu.device)
    labels = torch.zeros(gpu.cpu_model.ngeom, dtype=torch.long, device=gpu.device)
    labels[list(gpu.ids.wheel_geoms)] = 1
    labels[list(gpu.ids.terrain_geoms)] = 2
    rows = {}
    for i, (lane, name) in enumerate(SCENES):
        gpu.reset(ids, qpos=native["qpos0"][i:i+1], qvel=native["qvel0"][i:i+1], lanes=lane)
        gpu.reset_diagnostics()
        state, velocity, flags, nonwheel, contact_checks = [], [], [], [], []
        for tick in range(PHYSICS_STEPS):
            if tick % 2 == 0:
                u = torch.as_tensor(physical_action(tick), device=gpu.device)
                torque = servo_torque(u, gpu.qpos[:, 7:], gpu.qvel[:, 6:])
            gpu.step(torque, substeps=1)
            wheel, other, _ = gpu.contacts()
            state.append(gpu.qpos[0].clone())
            velocity.append(gpu.qvel[0].clone())
            flags.append(wheel[0].clone())
            nonwheel.append(other[0].clone())
            contact_checks.append(torch.stack(convex_contact_residual(gpu, sizes, labels)))
        q, v, wheel, other = (torch.stack(values).cpu().numpy() for values in (state, velocity, flags, nonwheel))
        dq, dv = q-native["qpos"][i], v-native["qvel"][i]
        diag = gpu.diagnostics()
        native_distance = float(native["wheel_min"][i])
        native_bad = bool(native["nonwheel"][i] or native["warnings"][i].any())
        contact_delta = (wheel != native["active"][i]).sum(axis=0)
        height_delta = float(abs(dq[:, 2]).max())
        callback = gpu.model.callback.contactfilter is not None
        contact_residual, violations, checked = torch.stack(contact_checks).cpu().numpy().T
        valid_contacts = bool(checked.sum() > 0 and violations.sum() == 0)
        passed = (callback and not native_bad and not other.any() and not diag["overflow"] and
                  not diag["nonfinite"] and min(native_distance, diag["min_wheel_contact_dist_m"]) > WHEEL_DEPTH_LIMIT_M
                  and height_delta <= .010 and valid_contacts and bool(wheel.any(axis=0).all())
                  and bool(native["active"][i].any(axis=0).all()))
        rows[name] = dict(lane=lane, passed=passed, callback_installed=callback, gpu=diag,
                          native_min_wheel_contact_dist_m=native_distance, native_nonwheel_contacts=bool(native["nonwheel"][i]),
                          gpu_nonwheel_contacts=bool(other.any()), native_warnings=native["warnings"][i].tolist(),
                          gpu_epa_residual_max_m=float(contact_residual.max()),
                          gpu_epa_contact_violations=int(violations.sum()), checked_wheel_box_contacts=int(checked.sum()),
                          native_contacted_geoms=[gpu.cpu_model.geom(g).name for g, touched in
                                                  zip(gpu.ids.terrain_geoms, native["road_pairs"][i]) if touched],
                          qpos_max_abs_error=float(abs(dq).max()), qvel_max_abs_error=float(abs(dv).max()),
                          base_xyz_max_abs_error_m=float(abs(dq[:, :3]).max()), base_height_max_abs_error_m=height_delta,
                          wheel_contact_disagreement_steps=contact_delta.tolist(),
                          native_wheel_contact_steps=native["active"][i].sum(axis=0).tolist(),
                          gpu_wheel_contact_steps=wheel.sum(axis=0).tolist())
    return dict(passed=all(r["passed"] for r in rows.values()), scenes=rows, physics_steps=PHYSICS_STEPS,
                physics_dt_s=.002, servo_dt_s=.004, action_dt_s=.020, engine_cpu=native["native_version"].item(),
                engine_gpu=mjw.__version__, wheel_distance_limit_m=WHEEL_DEPTH_LIMIT_M, height_tolerance_m=.010)


def gate_a4():
    import torch

    from .contract import ActionFIFO, inverse_rotate
    from .perception_map import SAMPLE_TICKS, LocalElevationMap
    from .physics import GPUPhysics
    from .resources import DevicePeak

    count, warmup, measured = 512, 12, 50
    with DevicePeak() as device_peak:
        gpu = GPUPhysics(count, "hard_course", seed=SEED)
        device = gpu.device
        ids = torch.arange(count, device=device)
        lanes = ids % 11
        gpu.reset(ids, lanes=lanes)
        spawn = gpu.qpos[:, 0].cpu().numpy()
        spawn_clearance = gpu.wheel_clearance().min().item()
        mapping = LocalElevationMap(count, device=device)
        fifo = ActionFIFO(count, device, default_delay=1)
        command = torch.zeros(count, 16, device=device)
        command[:, 3::4] = .4
        down = torch.tensor([0., 0., -1.], device=device)

        def step(tick):
            gpu.advance(fifo.push(command))
            packet = gpu.depth_rays() if tick % SAMPLE_TICKS == 0 else None
            return mapping.update(gpu.qvel[:, 9::4], gpu.qvel[:, 3:6],
                                  inverse_rotate(gpu.qpos[:, 3:7], down), packet)

        for tick in range(warmup):
            step(tick)
        torch.cuda.synchronize(device)
        gpu.reset_diagnostics()
        started = time.perf_counter()
        for tick in range(warmup, warmup+measured):
            features = step(tick)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter()-started
        finite = bool(torch.isfinite(features).all())
        observed_cells = float(features[:, 2].sum(dim=(1, 2)).mean())
        stats = gpu.diagnostics()
    memory = device_peak.report()
    passed = (finite and observed_cells > 0 and spawn_clearance > 0 and not stats["nonfinite"] and not stats["overflow"] and
              memory["board_peak_bytes"] < BOARD_LIMIT_BYTES)
    frames = count*measured
    return dict(passed=passed, num_envs=count, active_lanes=torch.bincount(lanes).tolist(),
                device=torch.cuda.get_device_name(device), warmup_control_ticks=warmup, measured_control_ticks=measured,
                scans_per_world=sum(k % SAMPLE_TICKS == 0 for k in range(warmup, warmup+measured)),
                elapsed_measured_s=elapsed, control_steps_per_s=frames/elapsed, physics_steps_per_s=frames*10/elapsed,
                spawn_x_range_m=[float(spawn.min()), float(spawn.max())], finite_map=finite,
                spawn_min_wheel_clearance_m=spawn_clearance,
                mean_final_observed_cells=observed_cells, physics=stats, memory=memory,
                phase_a_board_limit_bytes=BOARD_LIMIT_BYTES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate", choices=("a1", "a2", "a3", "a4"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--native-worker", type=Path)
    args = parser.parse_args()
    if not os.environ.get("D1_MJCF_DIR"):
        parser.error("Set D1_MJCF_DIR to the verified vendor asset directory")
    if args.native_worker:
        if args.gate not in ("a2", "a3"):
            parser.error("Only A2 and A3 use the native parity worker")
        native_worker(args.gate, args.native_worker)
        return 0
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        if args.gate == "a1":
            result = gate_a1()
        else:
            import torch

            torch.set_num_threads(1)
            with torch.inference_mode():
                result = {"a2": gate_a2, "a3": gate_a3, "a4": gate_a4}[args.gate]()
    except Exception as error:
        save(args.output, dict(gate=args.gate, passed=False, error=f"{type(error).__name__}: {error}",
                               wall_s=time.monotonic()-started))
        raise
    save(args.output, dict(gate=args.gate, wall_s=time.monotonic()-started, **result))
    print(f"{args.gate} {'passed' if result['passed'] else 'failed'} → {args.output}", flush=True)
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
