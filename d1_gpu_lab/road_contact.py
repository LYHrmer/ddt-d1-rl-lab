"""Narrow-phase repair for numerically impossible finite-road/cylinder contacts in MJWarp 3.11.

A road box is extruded along local Y. If the entire wheel lies between those
end faces, the separating direction is in XZ. For any unit direction n the gap
between the two support planes is a lower bound on the true signed distance.
Maximizing it gives the closest surfaces (or the minimum separating translation
in penetration). The wheel support includes both the 87 mm radius and the
projected 20 mm half-width at its *measured* orientation.
"""
from __future__ import annotations

import numpy as np
import warp as wp
from mujoco_warp._src.math import make_frame


@wp.func
def _gap(p: wp.vec3, axis: wp.vec3, box: wp.vec3, radius: float, half: float, n: wp.vec3):
    t = wp.dot(axis, n)
    cylinder_extent = half*wp.abs(t) + radius*wp.sqrt(wp.max(0., 1.-t*t))
    return wp.dot(p, n) - cylinder_extent - box[0]*wp.abs(n[0]) - box[2]*wp.abs(n[2])


@wp.func
def _angle(t: float):
    return wp.vec3(wp.cos(t), 0., wp.sin(t))


@wp.func
def _cardinal(k: int):
    if k == 0:
        return wp.vec3(1., 0., 0.)
    if k == 1:
        return wp.vec3(0., 0., 1.)
    if k == 2:
        return wp.vec3(-1., 0., 0.)
    return wp.vec3(0., 0., -1.)


@wp.func
def _finite_section(p: wp.vec3, axis: wp.vec3, box: wp.vec3, radius: float, half: float):
    """Maximum signed support separation and one witness midpoint, in the box frame."""
    nbest = wp.vec3(0., 0., 1.)
    best = _gap(p, axis, box, radius, half, nbest)
    # The four face normals and two cylinder cap/rim transitions are nondifferentiable maxima.
    for k in range(4):
        n = _cardinal(k)
        g = _gap(p, axis, box, radius, half, n)
        if g > best:
            best, nbest = g, n
    cusp = wp.vec3(-axis[2], 0., axis[0])
    if wp.length(cusp) > 1.e-8:
        cusp = wp.normalize(cusp)
        for k in range(2):
            g = _gap(p, axis, box, radius, half, cusp)
            if g > best:
                best, nbest = g, cusp
            cusp = -cusp
    # Interior maxima occur at corner/rim normals. Locate the best sector on
    # the unit circle then refine it, while retaining the exact axis/cap queries.
    width = 6.283185307179586/64.
    sector = int(0)
    sampled = float(-1.e30)
    for k in range(64):
        n = _angle(float(k)*width)
        g = _gap(p, axis, box, radius, half, n)
        if g > sampled:
            sampled, sector = g, k
    lo, hi = (float(sector)-1.)*width, (float(sector)+1.)*width
    for k in range(23):
        left, right = (2.*lo+hi)/3., (lo+2.*hi)/3.
        if _gap(p, axis, box, radius, half, _angle(left)) < _gap(p, axis, box, radius, half, _angle(right)):
            lo = left
        else:
            hi = right
    n = _angle((lo+hi)*.5)
    g = _gap(p, axis, box, radius, half, n)
    if g > best:
        best, nbest = g, n
    # Closest point on the wheel in the direction -n. At an exactly exposed
    # generator the axle coordinate is free; choose the point nearest the box corner.
    n = nbest
    t = wp.dot(axis, n)
    radial = n - axis*t
    radial_len = wp.length(radial)
    pw = p
    if radial_len > 1.e-7:
        pw -= radius*radial/radial_len
    if wp.abs(t) > 1.e-6:
        pw -= half*wp.sign(t)*axis
    elif wp.abs(n[0]) > 1.e-6 and wp.abs(n[2]) > 1.e-6:
        tangent = wp.vec3(-n[2], 0., n[0])
        corner = wp.vec3(wp.sign(n[0])*box[0], pw[1], wp.sign(n[2])*box[2])
        slide = wp.dot(tangent, axis)
        if wp.abs(slide) > 1.e-8:
            pw += axis*wp.clamp(wp.dot(corner-pw, tangent)/slide, -half, half)
    return best, n, pw - .5*best*n


@wp.kernel
def _query(p: wp.array[wp.vec3], axes: wp.array[wp.vec3], boxes: wp.array[wp.vec3],
           gap: wp.array[float], normal: wp.array[wp.vec3], midpoint: wp.array[wp.vec3]):
    i = wp.tid()
    g, n, pt = _finite_section(p[i], wp.normalize(axes[i]), boxes[i], .087, .020)
    gap[i] = g
    normal[i] = n
    midpoint[i] = pt


def query_geometry(centers, axes, box_half_sizes, device="cpu"):
    """Evaluate packaged wheel geometry using the same production float32 function on fixed poses."""
    arr = [np.asarray(v, dtype=np.float32) for v in (centers,axes,box_half_sizes)]
    arr = np.broadcast_arrays(*arr)
    if any(v.ndim != 2 or v.shape[1] != 3 for v in arr):
        raise ValueError("Expected three N-by-3 arrays of geometry")
    values = [wp.array(np.ascontiguousarray(v), dtype=wp.vec3, device=device) for v in arr]
    n = len(arr[0])
    out = [wp.empty(n, dtype=t, device=device) for t in (float,wp.vec3,wp.vec3)]
    wp.launch(_query, n, inputs=values, outputs=out, device=device)
    return tuple(v.numpy() for v in out)


@wp.kernel
def _repair(nacon: wp.array[int], worlds: wp.array[int], geoms: wp.array[wp.vec2i],
            labels: wp.array[int], size: wp.array2d[wp.vec3], xpos: wp.array2d[wp.vec3],
            xmat: wp.array2d[wp.mat33], dist: wp.array[float], pos: wp.array[wp.vec3],
            frame: wp.array[wp.mat33], counts: wp.array[int]):
    i = wp.tid()
    if i >= nacon[0]:
        return
    a, b = geoms[i][0], geoms[i][1]
    if labels[a]+labels[b] != 3 or labels[a] == 0 or labels[b] == 0:
        return
    wheel, road = a, b
    if labels[a] == 2:
        wheel, road = b, a
    world = worlds[i]
    size_id = world % size.shape[0]
    cyl, box = size[size_id, wheel], size[size_id, road]
    R = xmat[world, road]
    cmat = xmat[world, wheel]
    axis = wp.normalize(wp.transpose(R) @ wp.vec3(cmat[0,2],cmat[1,2],cmat[2,2]))
    p = wp.transpose(R) @ (xpos[world, wheel]-xpos[world, road])
    # Where a box end face in Y can be involved, leave 3D narrowphase in charge.
    span_y = cyl[1]*wp.abs(axis[1]) + cyl[0]*wp.sqrt(wp.max(0.,1.-axis[1]*axis[1]))
    side_clearance = box[1]-wp.abs(p[1])-span_y
    if side_clearance <= .01:
        return
    # A distance below any support-plane lower bound cannot describe this
    # pair. Permit 50 microns of FP32/contact tolerance before recomputing it.
    bound = float(-1.e30)
    for k in range(4):
        bound = wp.max(bound, _gap(p,axis,box,cyl[0],cyl[1],_cardinal(k)))
    if dist[i] >= bound-5.e-5:
        return
    signed, n, at = _finite_section(p,axis,box,cyl[0],cyl[1])
    # A separating translation this large might reach a lateral end before
    # the XZ section separates, so only the general 3D result is admissible.
    if -signed >= side_clearance:
        return
    dist[i] = signed
    pos[i] = xpos[world, road] + R @ at
    oriented = R @ n
    if a == wheel:
        oriented = -oriented
    frame[i] = make_frame(oriented)
    wp.atomic_add(counts, 0, 1)


def install(sim, native, ids):
    """Install the supported MJWarp contact callback and recapture the MJLab graph."""
    labels = np.zeros(native.ngeom, dtype=np.int32)
    labels[list(ids.wheel_geoms)] = 1
    for i in ids.terrain_geoms:
        if native.geom(i).name.startswith(("ramp_", "ripple_", "platform_")) and native.geom_type[i] == 6:
            labels[i] = 2
    labels = wp.array(labels, dtype=int, device=sim.wp_device)
    counts = wp.zeros(1, dtype=int, device=sim.wp_device)

    def contactfilter(model, data):
        c = data.contact
        wp.launch(_repair, data.naconmax, inputs=[data.nacon,c.worldid,c.geom,labels,model.geom_size,
                  data.geom_xpos,data.geom_xmat,c.dist,c.pos,c.frame,counts], device=sim.wp_device)

    sim.wp_model.callback.contactfilter = contactfilter
    sim.create_graph()
    return counts
