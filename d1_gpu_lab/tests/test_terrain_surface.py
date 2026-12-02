"""Check the new collision surface against the road specification and the reference panels."""
import argparse
import dataclasses
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from d1_gpu_lab.assets import TerrainConfig, _cpu_ground, make_model, model_ids
from d1_gpu_lab.assets.terrain_surface import add_profile


def road(lane, slope=None):
    """Independent source profiles in world metres."""
    step = None
    if slope is not None:
        peak = .7 * np.tan(np.deg2rad(abs(slope)))
        if slope > 0:
            return [.7, 1.4, 2.1], [0., peak, 0.], step
        return [-2., .7, 1.4], [peak, peak, 0.], step
    if lane == 7:
        xs = np.linspace(.6, 3.6, 16)
        hs = np.r_[0., np.random.default_rng(20261203).uniform(.002, .024, 14), 0.]
        return xs, hs, step
    if lane in (4, 5, 6, 8, 9, 10):
        step = {4: .020, 5: .040, 6: .060, 8: .030, 9: .040, 10: .060}[lane]
    if lane in (1, 2, 3, 8, 9, 10):
        angle = {1: 4, 2: 6, 3: 8, 8: 4, 9: 6, 10: 8}[lane]
        return [.7, 1.4, 2.1], [0., .7*np.tan(np.deg2rad(angle)), 0.], step
    return [], [], step


def probe_points(lane, slope):
    knots, heights, step = road(lane, slope)
    # Stay 0.2 mm to either side of vertical faces: a ray tangent to a face is ambiguous.
    near = np.asarray([k + delta for k in [*knots, 2.5, 3.3]
                       for delta in (-.0002, .0002)])
    longitudes = np.r_[np.linspace(-2.07, 3.67, 263), knots[1:-1], near]
    offsets = [-1.6502, -1.6498, -.83, -.037, .0, .631, 1.6498, 1.6502]
    xx, yy = np.meshgrid(longitudes, offsets)
    x, y = xx.ravel(), yy.ravel()
    expected = np.interp(x, knots, heights, left=0., right=0.) if len(knots) else np.zeros_like(x)
    if step:
        expected[(x > 2.5) & (x < 3.3)] = step
    expected[np.abs(y) > 1.65] = 0.
    return np.column_stack([x, y + (4*lane if slope is None else 0.)]), expected


def verify_surfaces():
    cases = [(TerrainConfig("course", seed=20261203), range(11), None)]
    cases.extend((TerrainConfig("ramp", slope_degrees=s), [0], s) for s in (-4., -6., -8.))
    spec_error = panel_difference = panel_difference_off_seams = 0.
    total = 0
    hfield_seconds = panel_seconds = 0.
    rows, seam_differences = [], []
    for cfg, lanes, slope in cases:
        field = make_model(dataclasses.replace(cfg, surface_model="heightfield"))
        panels = make_model(dataclasses.replace(cfg, surface_model="panels"))
        a, b = mujoco.MjData(field), mujoco.MjData(panels)
        mujoco.mj_forward(field, a)
        mujoco.mj_forward(panels, b)
        for model in (field, panels):
            ids = model_ids(model)
            assert np.all(model.geom_type[list(ids.wheel_geoms)] == mujoco.mjtGeom.mjGEOM_CYLINDER)
            np.testing.assert_allclose(model.geom_size[list(ids.wheel_geoms), :2],
                                       np.tile([.087, .020], (4, 1)), atol=0., rtol=0.)
            assert all(model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX for i in ids.platform_geoms)
        if cfg.kind == "course":
            assert field.nhfield == 7
            assert {field.geom(i).name for i in model_ids(field).platform_geoms} == {
                "platform_4", "platform_5", "platform_6", "platform_8", "platform_9", "platform_10"}
        for lane in lanes:
            xy, expected = probe_points(lane, slope)
            t0 = time.perf_counter()
            new = _cpu_ground(field, a, xy)
            t1 = time.perf_counter()
            old = _cpu_ground(panels, b, xy)
            t2 = time.perf_counter()
            hfield_seconds += t1 - t0
            panel_seconds += t2 - t1
            spec = float(np.max(np.abs(new - expected)))
            differences = np.abs(new - old)
            comparison = float(np.max(differences))
            contact_seams = np.isin(xy[:, 0], road(lane, slope)[0][1:-1])
            off_seams = float(np.max(differences[~contact_seams]))
            for point in np.flatnonzero(contact_seams & (differences > 5e-7)):
                seam_differences.append(dict(lane=lane, xy_m=xy[point].tolist(),
                                             old_panel_height_m=float(old[point]),
                                             new_field_height_m=float(new[point]),
                                             design_height_m=float(expected[point])))
            spec_error = max(spec_error, spec)
            panel_difference = max(panel_difference, comparison)
            panel_difference_off_seams = max(panel_difference_off_seams, off_seams)
            total += len(xy)
            rows.append(dict(lane=lane, standalone_slope_degrees=slope, point_count=len(xy),
                             max_abs_vs_spec_m=spec, max_abs_vs_panels_m=comparison))
    return dict(mujoco=mujoco.__version__, physics_integrations=0, points_per_surface=total,
                max_abs_vs_spec_m=spec_error, max_abs_vs_panels_m=panel_difference,
                max_abs_vs_panels_off_seams_m=panel_difference_off_seams,
                panel_seam_differences=seam_differences,
                heightfield_points_per_second=total/hfield_seconds,
                reference_panels_points_per_second=total/panel_seconds,
                tolerance_m=5e-7, lanes=rows)


def test_course_surface_matches_native_ray_heights():
    result = verify_surfaces()
    assert result["max_abs_vs_spec_m"] < result["tolerance_m"], result
    assert result["max_abs_vs_panels_off_seams_m"] < result["tolerance_m"], result
    # Two tilted legacy box end faces meet at a line. MuJoCo 3.11 vertical rays fall between
    # both at x=2.0 on this seeded ripple. Report every such ray; the new surface is continuous.
    assert all(row["lane"] == 7 and abs(row["xy_m"][0]-2.) < 1e-12
               for row in result["panel_seam_differences"]), result


def test_non_grid_breakpoints_rejected():
    with pytest.raises(ValueError, match="breakpoints"):
        add_profile(ET.Element("asset"), ET.Element("worldbody"), "road", 0.,
                    [0., .155, .7], [0., .03, 0.])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify_surfaces()
    if args.output:
        with args.output.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps({key: val for key, val in result.items() if key != "lanes"}, indent=2))
    if max(result["max_abs_vs_spec_m"], result["max_abs_vs_panels_off_seams_m"]) >= result["tolerance_m"]:
        raise SystemExit("equivalent-surface tolerance exceeded")
