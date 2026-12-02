"""Create a laterally uniform MuJoCo height field from the exact D1 road profile."""
import xml.etree.ElementTree as ET

import numpy as np


def add_profile(asset, world, geom_name, center_y_m, x_knots_m, height_knots_m, *,
                width_m=3.3, cell_m=.10, base_depth_m=.14):
    """Append a static hfield with every input breakpoint on a grid column.

    Columns increase along world x. Repeated rows span y, so the diagonal chosen by either
    engine cannot change the piecewise-linear surface. A separate box supplies a vertical step.
    """
    x = np.asarray(x_knots_m, dtype=float)
    h = np.asarray(height_knots_m, dtype=float)
    if (x.ndim != 1 or x.size < 2 or x.shape != h.shape or not np.isfinite(x).all()
            or not np.isfinite(h).all() or not np.all(np.diff(x) > 0.)):
        raise ValueError("expected finite ordered x/elevation knot pairs")
    dimensions = [width_m, cell_m, base_depth_m]
    if not np.isfinite([*dimensions, center_y_m]).all() or min(dimensions) <= 0.:
        raise ValueError("invalid road width, grid cell, origin or base depth")
    columns = (x - x[0]) / cell_m
    if int(round(columns[-1])) < 1 or not np.allclose(columns, np.rint(columns), atol=1e-8, rtol=0.):
        raise ValueError("road breakpoints must coincide with heightfield columns")
    nx = int(round(columns[-1])) + 1
    ny = max(2, int(round(width_m / cell_m)) + 1)
    xs = np.linspace(x[0], x[-1], nx)
    low = float(h.min())
    extent = float(h.max() - low) or 1e-6
    # MuJoCo normalizes inline elevations to [0, 1]. The geom origin and vertical scale
    # restore the desired heights in metres. A constant field is positioned at its only height.
    row = " ".join(format(v, ".12g") for v in (np.interp(xs, x, h) - low) / extent)
    label = geom_name + "_heightfield"
    half_length, half_width = (x[-1] - x[0]) / 2, width_m / 2
    ET.SubElement(asset, "hfield", name=label, nrow=str(ny), ncol=str(nx),
                  size=f"{half_length:.14g} {half_width:.14g} {extent:.14g} {base_depth_m:.14g}",
                  elevation=" ".join([row] * ny))
    ET.SubElement(world, "geom", name=geom_name, type="hfield", hfield=label, group="0",
                  pos=f"{x[0] + half_length:.14g} {center_y_m:.14g} {low:.14g}")
    return {
        "geom": geom_name, "asset": label,
        "bounds_m": [[float(x[0]), float(x[-1])], [center_y_m-half_width, center_y_m+half_width]],
        "grid_shape": [ny, nx],
        "grid_spacing_m": [width_m / (ny-1), float((x[-1]-x[0]) / (nx-1))],
        "source_x_m": x.tolist(), "source_height_m": h.tolist(),
    }
