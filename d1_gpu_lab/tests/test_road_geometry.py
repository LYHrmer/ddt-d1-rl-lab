"""Independent double-precision signed wheel/road distances from globally bounded support planes."""
from __future__ import annotations

import argparse
import heapq
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from d1_gpu_lab.assets import LANE_SPACING, TerrainConfig, make_model


ASSETS = Path(__file__).resolve().parents[1]/"assets"
FIXTURES = ("ramp_edge_regression.json", "ramp_local_edge_regression.json")
CERTIFICATE_M = 2e-10
DIST_TOL_M = .00005
ANGLE_TOL_DEG = 2.


def signed_reference(center, axis, box, radius, half_width):
    """Maximize the support-plane gap in the box XZ section, certifying the global bound."""
    center, axis, box = map(lambda value: np.asarray(value, dtype=np.float64), (center, axis, box))
    axis = axis/np.linalg.norm(axis)
    cx, cy, cz = center
    ax, ay, az = axis
    hx, hy, hz = box
    side_clearance = hy-abs(cy)-half_width*abs(ay)-radius*math.sqrt(max(0., 1.-ay*ay))
    if side_clearance <= 0.:
        raise ValueError("wheel's lateral envelope reaches a box end face")

    def gap(t):
        nx, nz = math.cos(t), math.sin(t)
        dot = ax*nx+az*nz
        radial = math.sqrt(max(0., 1.-dot*dot))
        support = radius*radial + half_width*abs(dot)
        distance = cx*nx + cz*nz - support - hx*abs(nx) - hz*abs(nz)
        # Any points w,b on the two solids give f(n) <= dot(n,w-b) for every n.
        # At direction t choose the closest support points so the upper bound touches f(t).
        disk = radius/radial if radial > 1e-14 else 0.
        cap = half_width*np.sign(dot)
        wx = cx-disk*(nx-dot*ax)-cap*ax
        wz = cz-disk*(nz-dot*az)-cap*az
        return distance, wx-hx*np.sign(nx), wz-hz*np.sign(nz)

    def arc_upper(left, right, dx, dz):
        direction = math.atan2(dz, dx) % math.tau
        if direction < left:
            direction += math.tau
        if direction <= right:
            return math.hypot(dx, dz)
        return max(dx*math.cos(t)+dz*math.sin(t) for t in (left, right))

    heap = []
    best, angle = -math.inf, 0.
    count = 0

    def add(left, right):
        nonlocal best, angle, count
        mid = .5*(left+right)
        upper = math.inf
        for t in (left, mid, right):
            value, dx, dz = gap(t)
            if value > best:
                best, angle = value, t
            upper = min(upper, arc_upper(left, right, dx, dz))
        heapq.heappush(heap, (-upper, left, right))
        count += 1

    cuts = set(np.linspace(0., math.tau, 17))
    cap_rim = (math.atan2(az, ax)+.5*math.pi) % math.tau
    cuts.update((cap_rim, (cap_rim+math.pi) % math.tau))
    cuts = sorted(cuts)
    for left,right in zip(cuts[:-1], cuts[1:]):
        add(left,right)
    while -heap[0][0] > best + CERTIFICATE_M:
        _, left, right = heapq.heappop(heap)
        mid = .5*(left+right)
        add(left,mid)
        add(mid,right)
    if best < -side_clearance:
        raise ValueError("an escaping translation could reach the finite box end face")
    normal = np.array([math.cos(angle), 0., math.sin(angle)])
    return float(best), normal, float(max(0., -heap[0][0]-best)), float(side_clearance), count


def degree_error(a, b):
    return float(np.rad2deg(np.arccos(np.clip(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)), -1., 1.))))


def poses():
    values = [("archived",0.,0.,(0.,0.,0.))]
    values += [(f"height_{mm:+g}mm",0.,mm*.001,(0.,0.,0.)) for mm in (-20.,-6.,-3.,-1.,-.01,.01,1.,3.,6.)]
    values += [(f"forward_{mm:+g}mm",mm*.001,0.,(0.,0.,0.)) for mm in (-6.,-2.,2.,6.)]
    for rotation in ((-4.,0.,0.),(4.,0.,0.), (0.,-3.,0.), (0.,3.,0.), (0.,0.,-5.),
                     (0.,0.,5.), (2.,-3.,7.),(-5.,1.,-4.)):
        values.append(("body_rotation_deg_"+",".join(map(str, rotation)),.002,-.002,rotation))
    return values


def reference_rows():
    rows = []
    for path in (ASSETS / name for name in FIXTURES):
        receipt = json.loads(path.read_text())
        snap = receipt["worst_record"]
        offset = -snap["lane"]*LANE_SPACING if receipt.get("input_frame") == "active_lane_local" else 0.
        model = make_model(TerrainConfig("course", seed=receipt["seed"], origin_y_m=offset, surface_model="panels"))
        if model.opt.disableflags & int(mj.mjtDisableBit.mjDSBL_NATIVECCD):
            raise ValueError("native GJK/EPA must be enabled")
        wheel, panel = (model.geom(g["name"]).id for g in snap["geoms"])
        if model.geom_type[wheel] != mj.mjtGeom.mjGEOM_CYLINDER or model.geom_type[panel] != mj.mjtGeom.mjGEOM_BOX:
            raise ValueError("archived geometry types changed")
        data = mj.MjData(model)
        for name, dx, dz, euler in poses():
            data.qpos[:] = snap["qpos_begin"]
            data.qpos[0] += dx
            data.qpos[2] += dz
            if any(euler):
                rotation = Rotation.from_quat(data.qpos[[4,5,6,3]])
                rotation = Rotation.from_euler("xyz", euler, degrees=True)*rotation
                data.qpos[3:7] = rotation.as_quat()[[3,0,1,2]]
            mj.mj_kinematics(model, data)
            matrix = data.geom_xmat[panel].reshape(3,3)
            center = matrix.T@(data.geom_xpos[wheel]-data.geom_xpos[panel])
            axis = matrix.T@data.geom_xmat[wheel].reshape(3,3)[:,2]
            distance, normal, bound, clearance, visits = signed_reference(
                center,axis,model.geom_size[panel],*model.geom_size[wheel,:2])
            witness = np.zeros(6)
            gjk = float(mj.mj_geomDistance(model,data,panel,wheel,.25,witness))
            native_normal = matrix.T@(witness[3:]-witness[:3])/gjk
            rows.append(dict(fixture=path.name, pose=name, center_box_m=center.tolist(), axle_box=axis.tolist(),
                             half_size_box_m=model.geom_size[panel].tolist(), radius_m=model.geom_size[wheel,0],
                             half_width_m=model.geom_size[wheel,1], lateral_free_margin_m=clearance,
                             gap_ref_m=distance, max_unresolved_m=bound, angular_intervals=visits,
                             normal_box_ref=normal.tolist(), native_gjk_m=gjk,
                             native_gjk_normal_box=native_normal.tolist(), distance_error_m=abs(gjk-distance),
                             angle_error_deg=degree_error(normal,native_normal),
                             mjw_archived_m=snap["signed_distance_m"] if name=="archived" else None))
    return rows


def summary(rows):
    distance = max(r["distance_error_m"] for r in rows)
    direction = max(r["angle_error_deg"] for r in rows)
    return dict(n=len(rows), separated=sum(r["gap_ref_m"]>0. for r in rows),
                penetrating=sum(r["gap_ref_m"]<0. for r in rows), physically_deeper_than_12mm=sum(r["gap_ref_m"]<-.012 for r in rows),
                max_distance_error_m=distance, max_normal_error_deg=direction,
                max_unresolved_m=max(r["max_unresolved_m"] for r in rows),
                minimum_finite_side_margin_m=min(r["lateral_free_margin_m"] for r in rows),
                distance_limit_m=DIST_TOL_M, direction_limit_deg=ANGLE_TOL_DEG,
                passed=bool(distance < DIST_TOL_M and direction<ANGLE_TOL_DEG))


def test_exact_circular_sections_and_lateral_exclusion():
    box, radius, half = [1.,2.,.1], .1, .02
    n = np.array([.6,0.,.8])
    for separation in (-.006, .0007, .05):
        c = [1.,0.,.1]+n*(radius+separation)
        d, normal, bound, _, _ = signed_reference(c,[0.,1.,0.],box,radius,half)
        assert abs(d-separation)<CERTIFICATE_M and bound<=1.01*CERTIFICATE_M
        assert degree_error(normal,n)<.01
    import pytest
    with pytest.raises(ValueError, match="lateral envelope"):
        signed_reference([.2,1.99,.1],[0.,1.,0.],box,radius,half)


def test_deep_overlap_near_finite_side_requires_3d():
    # Although the entire wheel is inside the box width with 25 mm of spare room,
    # the shortest escape here is lateral (65 mm). The infinite XZ section gives 157 mm.
    import pytest
    halfsize = [.35085466432841, 1.65, .07]
    center = [0.,1.605,0.]
    with pytest.raises(ValueError,match="finite box end face"):
        signed_reference(center,[0.,1.,0.],halfsize,.087,.02)
    xml = """<mujoco><option><flag multiccd="disable"/></option><worldbody>
             <geom type="box" size=".35085466432841 1.65 .07"/>
             <body pos="0 1.605 0" quat=".7071067811865476 -.7071067811865476 0 0">
             <freejoint/><geom type="cylinder" size=".087 .020"/></body></worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    mj.mj_kinematics(model, data)
    witness = np.zeros(6)
    distance = mj.mj_geomDistance(model, data, 0, 1, 1., witness)
    assert abs(distance+.065)<1e-8
    assert degree_error((witness[3:]-witness[:3])/distance,[0.,1.,0.])<1e-5


def test_saved_ramp_contacts_against_native_gjk():
    result = summary(reference_rows())
    assert result["passed"], result
    assert result["physically_deeper_than_12mm"] and result["separated"] and result["penetrating"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--compare-production-cpu",action="store_true")
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows=reference_rows()
    result=dict(native_mujoco=mj.mj_versionString(),physics_steps=0,controls_updates=0,rows=rows,summary=summary(rows))
    if args.compare_production_cpu:
        from d1_gpu_lab.road_contact import query_geometry
        predicted,normals,_=query_geometry(*[np.asarray([r[key] for r in rows]) for key in
                                              ("center_box_m","axle_box","half_size_box_m")],device="cpu")
        for r,pred,n in zip(rows,predicted,normals,strict=True):
            r.update(production_cpu_m=float(pred), production_cpu_angle_error_deg=degree_error(n,r["normal_box_ref"]))
        delta = max(abs(r["production_cpu_m"]-r["gap_ref_m"]) for r in rows)
        angle = max(r["production_cpu_angle_error_deg"] for r in rows)
        signed = all(np.sign(r["production_cpu_m"])==np.sign(r["gap_ref_m"]) for r in rows)
        deep = all((r["production_cpu_m"] < -.012)==(r["gap_ref_m"] < -.012) for r in rows)
        result["production_cpu"] = dict(max_distance_error_m=delta, max_normal_error_deg=angle,
            same_gap_sign=bool(signed), same_12mm_classification=bool(deep),
            passed=bool(delta < DIST_TOL_M and angle < ANGLE_TOL_DEG and signed and deep))
    with args.output.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print(result["summary"],result.get("production_cpu"),flush=True)
    raise SystemExit(0 if result["summary"]["passed"] and result.get("production_cpu", {}).get("passed",True) else 2)
