"""Compare native and Warp contact manifolds at the entrance and exit of the 30 mm D1 platform.

Sixteen prescribed poses, no integration. The robot is moved to the same poses in
all three models. Each surface type and wheel is assessed independently.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .assets import (HALF_WIDTH, LEGS, STEP_END, STEP_START, WHEEL_RADIUS, initial_qpos, make_model,
                     model_ids, scene_xml)


# Limits fixed before the first coupled CPU/GPU probe.
AGREEMENT = .95
DISTANCE_P95_M = .001
DISTANCE_MAX_M = .003
MAX_PENETRATION_M = .012
SURFACES = ("floor", "platform", "ramp")
POSITIONS = (
    ("approach", STEP_START-.15, "floor"), ("near_entry", STEP_START-.075, None),
    ("entry_edge", STEP_START-.040, None), ("on_top", STEP_START+.12, "platform"),
    ("on_top_before_exit", STEP_END-.12, "platform"), ("exit_edge", STEP_END+.040, None),
    ("near_exit", STEP_END+.075, None), ("after_exit", STEP_END+.15, "floor"),
)


def effective_ground(x):
    """Raise the wheel centre over a sharp edge according to the circular rim envelope."""
    corner_dx = np.maximum.reduce((STEP_START-x, x-STEP_END, np.zeros_like(x)))
    rounded = .030 + np.sqrt(np.maximum(0., WHEEL_RADIUS**2-corner_dx**2)) - WHEEL_RADIUS
    ramp = np.maximum(0., .7-np.abs(x-1.4))*math.tan(math.radians(4.))
    return np.maximum(ramp, rounded)


def fixture(model, front_x, roll_deg):
    """Place both axles geometrically, with 1.5 mm compression on the supporting side."""
    q = initial_qpos(model)
    d = mj.MjData(model)
    wheel = list(model_ids(model).wheel_geoms)
    roll, pitch = math.radians(roll_deg), 0.
    for _ in range(6):
        cr, sr, cp, sp = math.cos(roll/2), math.sin(roll/2), math.cos(pitch/2), math.sin(pitch/2)
        q[3:7] = (cr*cp, sr*cp, cr*sp, -sr*sp)
        d.qpos[:] = q
        mj.mj_kinematics(model, d)
        center = d.geom_xpos[wheel].copy()
        dx = front_x-center[:2, 0].mean()
        q[0] += dx
        center[:, 0] += dx
        vertical_axis = d.geom_xmat[wheel, 8]
        radial_extent = WHEEL_RADIUS*np.sqrt((1.-vertical_axis**2).clip(0)) + HALF_WIDTH*abs(vertical_axis)
        gap = center[:, 2]-radial_extent-effective_ground(center[:, 0])
        q[2] -= gap.min()+.0015
        wheelbase = center[:2, 0].mean()-center[2:, 0].mean()
        pitch += (gap[:2].min()-gap[2:].min())/wheelbase
    return q


def reference_with_vendor_ccd():
    # Restore vendor multi-contact on native GJK while keeping the same collision geometry.
    root = ET.fromstring(scene_xml("compound"))
    option = root.find("option")
    flag = option.find("flag")
    if flag.attrib != {"multiccd": "disable"}:
        raise ValueError("Expected the native model to use single-point native GJK")
    option.remove(flag)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def table():
    return {leg: {surface: dict(count=0, min_distance_m=None, max_normal_z=None, normal_force_n=0.)
                  for surface in SURFACES} for leg in LEGS}


def add_contact(result, ids, geom, distance, normal, force):
    a, b = (int(i) for i in geom)
    if a in ids.wheel_geoms and b in ids.terrain_geoms:
        wheel, terrain, up = a, b, -float(normal)
    elif b in ids.wheel_geoms and a in ids.terrain_geoms:
        wheel, terrain, up = b, a, float(normal)
    else:
        return
    region = "platform" if terrain in ids.platform_geoms else "floor" if terrain == ids.terrain_geoms[0] else "ramp"
    cell = result[LEGS[ids.wheel_geoms.index(wheel)]][region]
    cell["min_distance_m"] = min(cell["min_distance_m"], distance) if cell["count"] else distance
    cell["max_normal_z"] = max(cell["max_normal_z"], up) if cell["count"] else up
    cell["normal_force_n"] += float(force)
    cell["count"] += 1


def cpu_forward(model, q):
    data = mj.MjData(model)
    data.qpos[:] = q
    mj.mj_forward(model, data)
    if not np.isfinite(data.qacc).all():
        raise FloatingPointError("Nonfinite native forward dynamics")
    result = table()
    ids = model_ids(model)
    for j, c in enumerate(data.contact):
        if c.efc_address >= 0:
            wrench = np.empty(6)
            mj.mj_contactForce(model, data, j, wrench)
            add_contact(result, ids, c.geom, float(c.dist), c.frame[2], wrench[0])
    return result


def gpu_forward(poses):
    import torch
    import warp as wp
    from .physics import GPUPhysics

    gpu = GPUPhysics(len(poses), "compound")
    ids = torch.arange(len(poses), device=gpu.device)
    gpu.reset(ids, qpos=np.stack(poses))
    wp.synchronize_device(gpu.wp_device)
    d = gpu.data
    number = min(int(d.nacon.numpy()[0]), d.naconmax)
    g, addr, world = (a.numpy()[:number] for a in (d.contact.geom, d.contact.efc_address, d.contact.worldid))
    dist, frame = d.contact.dist.numpy()[:number], d.contact.frame.numpy()[:number]
    forces = d.efc.force.numpy()
    results = [table() for _ in poses]
    for i in range(number):
        col = int(addr[i, 0])
        if 0 <= col < d.njmax:
            j = int(world[i])
            # Elliptic cone: the first active constraint row is the normal contact force.
            add_contact(results[j], gpu.ids, g[i], float(dist[i]), frame[i, 0, 2], forces[j, col])
    return results, gpu.diagnostics()


def compare(rows, first, second):
    by_surface = {}
    for s in SURFACES:
        different, points_differ, errors, force_diffs = [], [], [], []
        for row in rows:
            for leg in LEGS:
                a, b = row[first][leg][s], row[second][leg][s]
                case = (row["position"], row["roll_deg"], leg)
                if bool(a["count"]) != bool(b["count"]):
                    different.append(case)
                if a["count"] != b["count"]:
                    points_differ.append(case)
                if a["count"] and b["count"]:
                    errors.append(abs(a["min_distance_m"]-b["min_distance_m"]))
                    force_diffs.append(abs(a["normal_force_n"]-b["normal_force_n"]))
        score = 1.-len(different)/(len(rows)*4)
        p95, high = (float(np.percentile(errors, 95)), max(errors)) if errors else (None, None)
        by_surface[s] = dict(agreement=score, mismatches=different, contact_count_disagreements=points_differ,
                             active_in_both=len(errors), distance_p95_m=p95, distance_max_m=high,
                             max_normal_force_difference_n=max(force_diffs) if force_diffs else None,
                             passed=score >= AGREEMENT and (not errors or (p95 <= DISTANCE_P95_M and high <= DISTANCE_MAX_M)))
    # Floor and platform both require actual active pairs for the declared comparison.
    passed = all(x["passed"] for x in by_surface.values()) and all(by_surface[s]["active_in_both"] for s in SURFACES[:2])
    return dict(first=first, second=second, passed=bool(passed), by_surface=by_surface)


def run():
    native = make_model("compound")
    vendor = reference_with_vendor_ccd()
    names = ("native_adapted", "native_vendor_ccd", "warp")
    rows, poses = [], []
    for roll in (0., 2.):
        for name, front_x, target in POSITIONS:
            q = fixture(native, front_x, roll)
            poses.append(q)
            rows.append(dict(position=name, front_center_x_m=front_x, roll_deg=roll, control_surface=target,
                             qpos=q.tolist(), native_adapted=cpu_forward(native, q), native_vendor_ccd=cpu_forward(vendor, q)))
    worlds, stats = gpu_forward(poses)
    for row, world in zip(rows, worlds, strict=True):
        row["warp"] = world
    pairs = [compare(rows, "native_adapted", "warp"), compare(rows, "native_vendor_ccd", "native_adapted"),
             compare(rows, "native_vendor_ccd", "warp")]
    controls, max_depth = [], {}
    for engine in names:
        for row in rows:
            target = row["control_surface"]
            if target and row["roll_deg"] == 0:
                for leg in LEGS[:2]:
                    cell = row[engine][leg][target]
                    controls.append(dict(engine=engine, position=row["position"], leg=leg, surface=target,
                                         passed=cell["count"] > 0 and cell["normal_force_n"] > 1. and cell["max_normal_z"] > .7))
        distances = [stats["min_distance_m"] for row in rows for surfaces in row[engine].values()
                     for stats in surfaces.values() if stats["count"]]
        max_depth[engine] = max(0., -min(distances))
    passed = (all(p["passed"] for p in pairs) and all(c["passed"] for c in controls)
              and max(max_depth.values()) <= MAX_PENETRATION_M and not stats["overflow"] and not stats["nonfinite"])
    return dict(status="PASS" if passed else "FAIL", native_cpu_mujoco=mj.__version__, total_fixed_poses=len(poses),
                physics_steps=0, gpu_forward_poses=len(poses), velocity="zero at every fixed pose",
                thresholds=dict(surface_agreement=AGREEMENT, distance_p95_m=DISTANCE_P95_M,
                                distance_max_m=DISTANCE_MAX_M, max_penetration_m=MAX_PENETRATION_M,
                                control_minimum_normal_force_n=1., control_minimum_vertical_normal=.7),
                native_adapted_disableflags=native.opt.disableflags, native_vendor_disableflags=vendor.opt.disableflags,
                comparisons=pairs, controls=controls, maximum_wheel_ground_penetration_m=max_depth,
                diagnostics=stats, poses=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    path = parser.parse_args().output
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        report = run()
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")
    print(json.dumps({key: report[key] for key in ("status", "total_fixed_poses", "maximum_wheel_ground_penetration_m")}))
    raise SystemExit(0 if report["status"] == "PASS" else 2)
