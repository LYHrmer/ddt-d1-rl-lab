"""Locate the active contact of greatest penetration in the exact 52-tick throughput fixture."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .assets import LANE_SPACING, TerrainConfig, initial_qpos, make_model, model_ids


SEED = 20261203
START_X = (0., .87, 1.43, .94, 2.19, 2.20, 2.19, .86, .9, 2.2, .86)
START_DZ = (0., .02, .074, .05, .011, .024, .034, .018, .03, .018, .04)
DEPTH_LIMIT = .012


def native_at_pose(model, snapshot, pair):
    """Replay the beginning of one solver interval. Its saved qpos retains exact float32 values."""
    data = mj.MjData(model)
    data.qpos[:] = snapshot["qpos_begin"]
    data.qvel[:] = snapshot["qvel_begin"]
    data.ctrl[:] = snapshot["torque"]
    mj.mj_forward(model, data)
    same_pair = []
    world_ground_min = 0.
    terrain = set(model_ids(model).terrain_geoms)
    for idx, c in enumerate(data.contact):
        if c.efc_address < 0:
            continue
        a, b = map(int, c.geom)
        if (a in terrain) != (b in terrain):
            world_ground_min = min(world_ground_min, float(c.dist))
        if {a, b} == set(pair):
            wrench = np.zeros(6)
            mj.mj_contactForce(model, data, idx, wrench)
            same_pair.append(dict(geom=[a, b], signed_distance_m=float(c.dist), position=c.pos.tolist(),
                                  normal=c.frame[:3].tolist(), normal_force_n=float(wrench[0])))
    segment = np.zeros(6)
    signed = mj.mj_geomDistance(model, data, *pair, 1., segment)
    return dict(native_disableflags=int(model.opt.disableflags), active_pair=same_pair,
                deepest_active_pair_distance_m=min((r["signed_distance_m"] for r in same_pair), default=None),
                pair_distance_query_m=signed, closest_pair_points=segment.reshape(2, 3).tolist(),
                world_ground_min_m=world_ground_min, geom_centers=data.geom_xpos[list(pair)].tolist(),
                geom_rotations=data.geom_xmat[list(pair)].reshape(2, 3, 3).tolist())


def describe_geom(model, i):
    body = model.body(int(model.geom_bodyid[i])).name
    return dict(id=i, name=model.geom(i).name, body=body, type=mj.mjtGeom(int(model.geom_type[i])).name,
                size=model.geom_size[i].tolist(), margin_m=float(model.geom_margin[i]))


def capture(gpu, world, begin, velocity, torque, substep):
    """Look up the contact in the solver array independently of the reduction in physics.py."""
    import warp as wp

    d = gpu.data
    count = min(int(d.nacon.numpy()[0]), d.naconmax)
    cid = np.flatnonzero(d.contact.worldid.numpy()[:count] == world)
    efc = d.contact.efc_address.numpy()[cid, 0]
    ids = d.contact.geom.numpy()[cid]
    ground = np.isin(ids, gpu.ids.terrain_geoms)
    valid = (efc >= 0) & (efc < d.njmax) & np.logical_xor(ground[:, 0], ground[:, 1])
    cid = cid[valid]
    rawdist = d.contact.dist.numpy()
    row = int(cid[np.argmin(rawdist[cid])])
    a, b = map(int, d.contact.geom.numpy()[row])
    address = int(d.contact.efc_address.numpy()[row, 0])
    model = gpu.cpu_model
    ident = int(wp.to_torch(d.efc.id)[world, address].item())
    force = float(wp.to_torch(d.efc.force)[world, address].item())
    return dict(substep=substep, tick=substep//10 if substep >= 0 else None,
                substep_in_tick=substep%10 if substep >= 0 else None, reset=substep < 0,
                time_begin_s=max(0, substep)*.002, world=world, lane=world%11, phase_index=world%8,
                qpos_begin=begin[world].cpu().tolist(), qvel_begin=velocity[world].cpu().tolist(),
                qpos_endpoint=gpu.qpos[world].cpu().tolist(), torque=torque[world].cpu().tolist(),
                global_contact_index=row, efc_row=address, normal_force_n=force, efc_contact_id=ident,
                constraint_points_back_to_contact=ident == row, active_world_ground_count=len(cid),
                pair=[a, b], geoms=[describe_geom(model, a), describe_geom(model, b)],
                signed_distance_m=float(rawdist[row]), position=d.contact.pos.numpy()[row].tolist(),
                normal=d.contact.frame.numpy()[row, 0].tolist(), include_margin_m=float(d.contact.includemargin.numpy()[row]),
                geom_centers=wp.to_torch(d.geom_xpos)[world, [a, b]].cpu().tolist(),
                geom_rotations=wp.to_torch(d.geom_xmat)[world, [a, b]].cpu().tolist())


def run(n, local_course=False, surface_model="panels"):
    import torch
    from .contract import ActionFIFO, servo_torque
    from .physics import GPUPhysics

    with torch.inference_mode():
        config = TerrainConfig("course", seed=SEED, surface_model=surface_model)
        gpu = GPUPhysics(n, config, seed=SEED, local_course=local_course, repair_road_contact=False)
        ids = torch.arange(n, device=gpu.device)
        lanes = ids % 11
        poses = torch.tensor([initial_qpos(gpu.cpu_model, j).tolist() for j in range(11)],
                             device=gpu.device, dtype=torch.float32)[lanes]
        poses[:, 0] = torch.tensor(START_X, device=gpu.device)[lanes]
        poses[:, 2] += torch.tensor(START_DZ, device=gpu.device)[lanes]
        gpu.reset(ids, qpos=poses, lanes=lanes)
        fifo = ActionFIFO(n, gpu.device)
        leg = torch.arange(16, device=gpu.device)*.4
        phase = (ids%8).float()[:, None]/10
        minima = np.zeros(n)
        first = np.full(n, -2)
        deepest = None

        def sample(begin, velocity, torque, substep):
            nonlocal deepest
            values = gpu.contacts()[2].cpu().numpy()
            np.minimum(values, minima, out=minima)
            first[(values < -DEPTH_LIMIT) & (first == -2)] = substep
            world = int(values.argmin())
            previous = deepest["signed_distance_m"] if deepest else 0.
            if values[world] < previous:
                deepest = capture(gpu, world, begin, velocity, torque, substep)
                if abs(values[world]-deepest["signed_distance_m"]) > 1.e-6:
                    raise ValueError("The active solver rows do not reproduce the per-world depth reduction")

        sample(gpu.qpos, gpu.qvel, gpu.ctrl, -1)
        for tick in range(52):
            action = fifo.push(.06*torch.sin(tick*.13 + phase + leg))
            for servo in range(5):
                torque = servo_torque(action, gpu.qpos[:, 7:], gpu.qvel[:, 6:])
                for micro in range(2):
                    begin, velocity = gpu.qpos.clone(), gpu.qvel.clone()
                    gpu.step(torque, substeps=1)
                    sample(begin, velocity, torque, tick*10+servo*2+micro)
        diagnostics = gpu.diagnostics()
    if deepest is None:
        raise RuntimeError("No penetrating terrain interaction reproduced")
    # Keep all CCD variants on this same captured pose to distinguish solver settings and geometric overlap.
    pair = deepest["pair"]
    variants = {}
    for name, flags in (("both_disabled", ("mjDSBL_MULTICCD", "mjDSBL_NATIVECCD")),
                        ("single_point_native_gjk", ("mjDSBL_MULTICCD",)), ("vendor", ())):
        y = -deepest["lane"]*LANE_SPACING if local_course else 0.
        m = make_model(TerrainConfig("course", seed=SEED, origin_y_m=y, surface_model=surface_model))
        mask = int(mj.mjtDisableBit.mjDSBL_MULTICCD) | int(mj.mjtDisableBit.mjDSBL_NATIVECCD)
        m.opt.disableflags = (int(m.opt.disableflags) & ~mask) | sum(int(getattr(mj.mjtDisableBit, v)) for v in flags)
        variants[name] = native_at_pose(m, deepest, pair)
    native = variants["single_point_native_gjk"]
    cpu_dist = native["deepest_active_pair_distance_m"]
    below = deepest["signed_distance_m"] < -DEPTH_LIMIT
    if not below:
        cause = "No active ground contact exceeds the 12 mm penetration limit on this replay."
    elif not deepest["constraint_points_back_to_contact"]:
        cause = "The active constraint does not identify the sampled contact. Inspect the buffer or index bookkeeping."
    elif cpu_dist is None or cpu_dist >= -DEPTH_LIMIT:
        cause = "The GPU constraint is deep but native mj_forward finds no comparable overlap at the exact same pose."
    else:
        cause = "Native mj_forward reproduces a deep same-pair overlap at the beginning of the GPU interval."
    return dict(status="COMPLETE", training_updates=0, seed=SEED, worlds=n, ticks=52, substeps_per_world=520,
                frame="active_lane_local" if local_course else "original_global",
                surface_model=surface_model,
                same_pose_geom_center_error_m=float(abs(np.asarray(deepest["geom_centers"])-
                    np.asarray(native["geom_centers"])).max()),
                penetration_limit_m=DEPTH_LIMIT, benchmark_source_sha256=hashlib.sha256(
                    Path(__file__).with_name("bench_gpu.py").read_bytes()).hexdigest(),
                convention="Reset is -1. Tick and substep are zero-based. Euler contacts precede integration.",
                sampled_deepest_matches_running_min=abs(deepest["signed_distance_m"]-diagnostics["min_contact_dist_m"])<1.e-6,
                count_worlds_over_limit=int((minima < -DEPTH_LIMIT).sum()),
                lane_worst_m=[float(minima[np.arange(n)%11 == j].min()) for j in range(11)],
                first_violation_substep_by_world=[int(x) if x != -2 else None for x in first],
                worst_record=deepest, same_pose_native=variants, assessment=cause, physics=diagnostics)


def translate_pose(receipt):
    """Vary only the Y origin. Compile fresh static BVHs and world-geom poses for each origin."""
    import gc
    import mujoco_warp as mjw
    import warp as wp

    original = json.loads(receipt.read_text())["worst_record"]
    a, b = original["pair"]
    old_y = original["lane"]*LANE_SPACING
    offsets = sorted(set([0., 12., old_y]))
    rows, stats = [], []
    perturbations = np.asarray([0., -.00001, .00001])
    for dest in offsets:
        config = TerrainConfig("course", seed=SEED, origin_y_m=dest-old_y, surface_model="panels")
        native = make_model(config)
        with wp.ScopedDevice("cuda:0"):
            # This zero-integration probe needs one forward, no PPO, training
            # environment, graph capture, graphics, or Torch allocations.
            upload = make_model(config, for_warp=True)
            model = mjw.put_model(upload)
            cpu_data = mj.MjData(upload)
            mj.mj_forward(upload, cpu_data)
            d = mjw.put_data(upload, cpu_data, nworld=len(perturbations), nconmax=48, njmax=160)
            q = np.tile(original["qpos_begin"], (len(perturbations), 1))
            q[:, 1] += dest-old_y
            q[:, 2] += perturbations
            for dst, src in ((d.qpos, q), (d.qvel, np.tile(original["qvel_begin"], (len(q), 1))),
                             (d.ctrl, np.tile(original["torque"], (len(q), 1)))):
                wp.copy(dst, wp.array(src, dtype=float, device="cuda:0"))
            del dst, src
            mjw.forward(model, d)
            wp.synchronize_device("cuda:0")
            count = min(int(d.nacon.numpy()[0]), d.naconmax)
            geoms = d.contact.geom.numpy()[:count]
            world = d.contact.worldid.numpy()[:count]
            active = d.contact.efc_address.numpy()[:count, 0] >= 0
            pair = np.all(geoms == [a, b], axis=1) | np.all(geoms == [b, a], axis=1)
            distances = d.contact.dist.numpy()[:count]
            centers = d.geom_xpos.numpy()[:, [a, b]]
            for j, dz in enumerate(perturbations):
                q32 = q[j].astype(np.float32).astype(float)
                ref = native_at_pose(native, dict(original, qpos_begin=q32), [a, b])
                mask = active & pair & (world == j)
                native_dist = ref["deepest_active_pair_distance_m"]
                actual = min(map(float, distances[mask]), default=None)
                err = abs(actual-native_dist) if native_dist is not None and actual is not None else None
                expected = np.asarray(original["geom_centers"], dtype=float)
                expected[:, 1] += dest-old_y
                for ix, g in enumerate([a, b]):
                    if native.geom_bodyid[g] != 0:
                        expected[ix, 2] += dz
                ref_centers = np.asarray(ref["geom_centers"])
                gpu_err = float(abs(np.diff(centers[j], axis=0)-np.diff(expected, axis=0)).max())
                cpu_err = float(abs(np.diff(ref_centers, axis=0)-np.diff(expected, axis=0)).max())
                rows.append(dict(lane_center_y_m=dest, vertical_perturbation_m=float(dz), gpu_min_signed_m=actual,
                                 native_min_signed_m=native_dist, absolute_error_m=err,
                                 gpu_geom_centers=centers[j].tolist(), native_geom_centers=ref_centers.tolist(),
                                 geom_center_error_m=float(np.abs(centers[j]-ref_centers).max()),
                                 gpu_relative_geometry_error_m=gpu_err, native_relative_geometry_error_m=cpu_err,
                                 limit_exceeded=actual is not None and actual < -DEPTH_LIMIT))
            stats.append(dict(lane_center_y_m=dest, nacon=int(d.nacon.numpy()[0]), naconmax=int(d.naconmax),
                              nj_peak=int(d.nefc.numpy().max()), njmax=int(d.njmax),
                              overflow=bool(d.overflow.numpy().any()), finite=bool(np.isfinite(d.qacc.numpy()).all())))
            del d, cpu_data, upload, model, native
            gc.collect()
            wp.synchronize_device("cuda:0")
    baseline = next(r for r in rows if r["lane_center_y_m"] == old_y and r["vertical_perturbation_m"] == 0.)
    local = next(r for r in rows if r["lane_center_y_m"] == 0. and r["vertical_perturbation_m"] == 0.)
    fixture_ok = all(max(r["geom_center_error_m"],r["gpu_relative_geometry_error_m"],
                         r["native_relative_geometry_error_m"]) < .00001 and
                     r["native_min_signed_m"] is not None for r in rows)
    return dict(status="COMPLETE", physics_steps=0, training_updates=0, fixture_sha256=hashlib.sha256(
        receipt.read_bytes()).hexdigest(), original_pair=original["geoms"], original_lane_center_y_m=old_y,
        original_gpu_distance_m=original["signed_distance_m"], closest_same_pose_at_original_location=baseline,
        closest_same_pose_at_zero=local, all_relative_poses_valid=fixture_ok,
        same_pair_observed_at_zero=local["native_min_signed_m"] is not None and local["gpu_min_signed_m"] is not None,
        same_contact_reproduced=(baseline["gpu_min_signed_m"] is not None and
            abs(baseline["gpu_min_signed_m"]-original["signed_distance_m"]) < .001),
        rows=rows, diagnostics=stats)


def localized_regression(local_fixture=False):
    """Retest the captured wheel/edge failure using the normal localized GPU reset, contacts and sensors."""
    import torch
    import warp as wp
    from .assets import cpu_ground_samples, cpu_rays
    from .physics import GPUPhysics

    artifact = Path(__file__).with_name("assets")/(
        "ramp_local_edge_regression.json" if local_fixture else "ramp_edge_regression.json")
    record = json.loads(artifact.read_text())
    sample = record["worst_record"]
    lane = sample["lane"]
    config = TerrainConfig("course", seed=record["seed"], course_anchor=True)
    native = make_model(config)
    # Float64 native GJK independently measures the true edge separation even
    # if both active-solvers omit a force on a sub-millimetre air gap.
    panel = make_model(TerrainConfig("course", seed=record["seed"], course_anchor=True, surface_model="panels"))
    a, b = [native.geom(g["name"]).id for g in sample["geoms"]]
    old_a, old_b = [panel.geom(g["name"]).id for g in sample["geoms"]]
    if [old_a, old_b] != sample["pair"]:
        raise ValueError("Expected the archived wheel and its opposing terrain geometry to retain their names")
    dz = np.asarray([0., -.00001, .00001, -.0025, -.003])
    q = np.tile(sample["qpos_begin"], (len(dz), 1))
    q[:, 2] += dz
    rows = []
    with torch.inference_mode():
        gpu = GPUPhysics(len(dz), config, seed=record["seed"])
        ids = torch.arange(len(dz), device=gpu.device)
        initial = q.copy()
        if local_fixture:
            initial[:, 1] += lane*LANE_SPACING
        gpu.reset(ids, qpos=initial, qvel=np.tile(sample["qvel_begin"], (len(dz), 1)), lanes=lane)
        if local_fixture:
            # Re-encoding a near-zero float32 Y via +32/-32 would erase low
            # bits. Restore the exact post-translation coordinate for this fixture.
            gpu.qpos[:, 1] = torch.tensor(q[:, 1], device=gpu.device, dtype=torch.float32)
        gpu.ctrl[:] = torch.tensor(sample["torque"], device=gpu.device)
        with gpu._work_stream():
            gpu.sim.forward()
            gpu._sample()
        gpu_rays = gpu.rays().cpu().numpy()
        gpu_ground = gpu.ground_samples().cpu().numpy()
        wp.synchronize_device(gpu.wp_device)
        d = gpu.data
        n = min(int(d.nacon.numpy()[0]), d.naconmax)
        geom = d.contact.geom.numpy()[:n]
        mask = (d.contact.efc_address.numpy()[:n, 0] >= 0) & (
            np.all(geom == [a, b], axis=1) | np.all(geom == [b, a], axis=1))
        world, distance = d.contact.worldid.numpy()[:n], d.contact.dist.numpy()[:n]
        address = d.contact.efc_address.numpy()[:n, 0]
        force = d.efc.force.numpy()
        centers = d.geom_xpos.numpy()[:, [a, b]]
        for j, height_delta in enumerate(dz):
            ref = mj.MjData(native)
            ref.qpos[:] = q[j].astype(np.float32)
            if not local_fixture:
                ref.qpos[1] -= lane*LANE_SPACING
            ref.mocap_pos[0, 1] = -lane*LANE_SPACING
            ref.qvel[:] = sample["qvel_begin"]
            ref.ctrl[:] = sample["torque"]
            mj.mj_forward(native, ref)
            old = mj.MjData(panel)
            old.qpos[:] = ref.qpos
            old.qvel[:] = ref.qvel
            old.ctrl[:] = ref.ctrl
            old.mocap_pos[0, 1] = ref.mocap_pos[0, 1]
            mj.mj_forward(panel, old)
            geometry_reference = mj.mj_geomDistance(panel, old, old_a, old_b, 1., None)
            native_distances = []
            native_force = 0.
            for index, c in enumerate(ref.contact):
                if c.efc_address >= 0 and set(c.geom) == {a,b}:
                    native_distances.append(float(c.dist))
                    wrench = np.empty(6)
                    mj.mj_contactForce(native, ref, index, wrench)
                    native_force += float(wrench[0])
            native_distance = min(native_distances, default=None)
            device_rows = mask & (world == j)
            gpu_distance = min(map(float, distance[device_rows]), default=None)
            gpu_force = float(force[j, address[device_rows]].sum())
            err = abs(gpu_distance-native_distance) if gpu_distance is not None and native_distance is not None else None
            frame_error = float(abs(centers[j]-ref.geom_xpos[[a,b]]).max())
            ray_error = float(abs(gpu_rays[j]-cpu_rays(native, ref)).max())
            ground_error = float(abs(gpu_ground[j]-cpu_ground_samples(native, ref)).max())
            if height_delta > -.001:
                separated = 0. < geometry_reference < .0012
                emitted = [v for v in (native_distance, gpu_distance) if v is not None]
                pair_ok = separated and all(abs(v-geometry_reference) <= .0001 for v in emitted) and (
                    (err is not None and err <= .0001) or max(native_force,gpu_force) < 1.)
            else:
                pair_ok = (geometry_reference < -.001 and err is not None and err <= .0001 and
                           max(gpu_distance,native_distance) < 0. and min(native_force,gpu_force) > 1. and
                           abs(gpu_force-native_force) <= max(5.,.25*native_force))
            passed = bool(pair_ok and frame_error <= .00001 and ray_error <= .0001 and ground_error <= .0001)
            rows.append(dict(vertical_perturbation_m=float(height_delta), native_panel_signed_reference_m=geometry_reference,
                             native_pair_m=native_distance, warp_pair_m=gpu_distance, distance_error_m=err,
                             native_force_n=native_force, warp_force_n=gpu_force, geom_position_error_m=frame_error,
                             ray_error_m=ray_error, critic_height_error_m=ground_error, passed=passed))
        stats = gpu.diagnostics()
    passed = all(r["passed"] for r in rows) and not (stats["overflow"] or stats["nonfinite"])
    return dict(status="PASS" if passed else "FAIL", physics_steps=0, surface_model=config.surface_model,
                vertical_perturbations_m=dz.tolist(), corrected_contact_rows=stats["road_geometry_repairs"],
                min_loaded_force_n=1., max_loaded_force_error_rule="max(5 N, 25 percent of native force)",
                original_frame="local" if local_fixture else "global", original_warp_distance_m=sample["signed_distance_m"],
                fixture_sha256=hashlib.sha256(
                    artifact.read_bytes()).hexdigest(), max_allowed_distance_and_ray_error_m=.0001,
                max_allowed_geom_position_error_m=.00001, rows=rows, diagnostics=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--num-envs", type=int, default=256, choices=(88, 256, 512, 1024))
    mode.add_argument("--translate-pose", type=Path, help="Fixed GPU/CPU coordinate-origin probe based on an existing trace.")
    mode.add_argument("--regression", action="store_true", help="Retest the packaged failure through GPUPhysics.")
    mode.add_argument("--regression-local", action="store_true", help="Retest the second failure at its exact local float32 Y.")
    parser.add_argument("--local-course", action="store_true", help="Reproduce the 52 ticks with the course anchor enabled.")
    parser.add_argument("--surface-model", choices=("panels","heightfield"), default="panels",
                        help="Ground model for the 52-tick trace. Historical control uses panels.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        if args.regression or args.regression_local:
            report = localized_regression(args.regression_local)
        elif args.translate_pose:
            report = translate_pose(args.translate_pose)
        else:
            report = run(args.num_envs, local_course=args.local_course, surface_model=args.surface_model)
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    keys = (("status","rows") if args.regression or args.regression_local else
            ("same_contact_reproduced", "closest_same_pose_at_original_location", "closest_same_pose_at_zero")
            if args.translate_pose else ("assessment", "count_worlds_over_limit", "lane_worst_m"))
    print(json.dumps({k: report[k] for k in keys}))
    if (args.regression or args.regression_local) and report["status"] != "PASS":
        raise SystemExit(2)
