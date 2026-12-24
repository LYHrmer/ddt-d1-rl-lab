"""Compile one D1 collision model for native MuJoCo and MJWarp from the vendor XML."""
from __future__ import annotations

import dataclasses
import hashlib
import math
import os
from pathlib import Path
import weakref
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from ..map_geometry import (DEPTH_DIRECTIONS, DEPTH_ORIGIN, GRID_XY, NOMINAL_HEIGHT, NX, NY,
                              RAY_MAX as DEPTH_MAX, RAY_MIN as DEPTH_MIN)


VENDOR = Path("src/ddt_ros2_control/urdfs/d1_description/mujoco")
ROBOT_SHA = "64b7ba2887d011cfaefe22fe589c71596c0fa2ba0c0d64c5533c26fbe7e64757"
SCENE_SHA = "6393022ef80837b603ff59a30f5b06e7a7dc9dbd93209a3a2fab46dbee6784a5"
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = tuple(f"{leg}_{axis}_joint" for leg in LEGS for axis in ("hip", "thigh", "calf", "foot"))
WHEEL_RADIUS, HALF_WIDTH = .087, .020
STEP_START, STEP_END = 2.5, 3.3
LANE_SPACING = 4.
HARD_LANES = ((0, 1, 2), (0, 3, 4, 5, 7), (0, 3, 6, 7, 7, 8), (0, 6, 7, 7, 8, 9, 9, 10))
HARD_LANE_COUNT = len({lane for level in HARD_LANES for lane in level})
HARD_START_RANGE = (-.6, .4)
HARD_EDGE = 2.5
HARD_GAP_WIDTH = .16
HARD_VOID_FLOOR_M = -.30
RAY_MAX = 1.5
# Four fixed fan beams from two forward mounts. A nearer hit on D1 masks the range.
RAY_ORIGINS = np.array([[.36, y, .035] for y in (.165, .165, -.165, -.165)])
RAY_DIRECTIONS = np.array([[math.cos(a), 0., -math.sin(a)]
                           for a in np.deg2rad([55., 37., 55., 37.])])
GROUND_OFFSETS = np.array([[x, y, 0.] for x in (.28, -.10) for y in (.20, -.20)])
SURFACES = ("flat", "ramp", "step", "ripple", "compound", "course", "hard_course")


@dataclasses.dataclass(frozen=True)
class TerrainConfig:
    kind: str = "flat"
    slope_degrees: float = 4.
    step_height_m: float = .030
    seed: int = 0
    origin_y_m: float = 0.
    course_anchor: bool = False
    surface_model: str = "panels"

    def __post_init__(self):
        if self.kind not in SURFACES:
            raise ValueError(f"Unknown terrain {self.kind!r}. Expected one of {SURFACES}.")
        if self.surface_model not in ("heightfield", "panels"):
            raise ValueError("Expected a heightfield or the diagnostic panel geometry")
        if self.kind == "hard_course" and self.surface_model != "panels":
            raise ValueError("Hard-course ramps, risers and the gap require boxes")
        if not 4 <= abs(self.slope_degrees) <= 8 or not .020 <= self.step_height_m <= .060:
            raise ValueError("Slope magnitude must lie in [4,8] degrees and step height in [.020,.060] m")


def vendor_directory():
    configured = os.environ.get("D1_MJCF_DIR")
    paths = ([Path(configured)] if configured else
             [Path(__file__).resolve().parents[2] / VENDOR, Path.home() / "ddt_ros2_ws" / VENDOR])
    for path in paths:
        if all((path/f).is_file() for f in ("robot.xml", "scene.xml")):
            return path
    raise FileNotFoundError("Set D1_MJCF_DIR to the vendor directory containing robot.xml and scene.xml")


def _source(name, sha):
    raw = (vendor_directory()/name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Changed vendor input: {name}")
    return ET.fromstring(raw)


def _numbers(values):
    return " ".join(f"{v:.14g}" for v in values)


def _panel(world, name, y, x0, x1, z0, z1):
    """Place a finite box whose top face connects the specified world-space endpoints."""
    theta = -math.atan2(z1-z0, x1-x0)
    depth = .07
    mid_x = (x0+x1)/2 - depth*math.sin(theta)
    mid_z = (z0+z1)/2 - depth*math.cos(theta)
    ET.SubElement(world, "geom", type="box", name=name, group="0",
                  pos=_numbers((mid_x, y, mid_z)),
                  size=_numbers((math.hypot(x1-x0, z1-z0)/2, 1.65, depth)),
                  quat=_numbers((math.cos(theta/2), 0., math.sin(theta/2), 0.)))


def _hard_road(world, seed):
    """Eleven finite lanes, including a real lower floor between gap lips."""
    edge, start, end, bottom = HARD_EDGE, -4., 21., -.50

    def platform(lane, section, x0, x1, top):
        ET.SubElement(world, "geom", name=f"platform_hard_{lane}_{section}", type="box", group="0",
                      pos=_numbers(((x0+x1)/2, LANE_SPACING*lane, (top+bottom)/2)),
                      size=_numbers(((x1-x0)/2, 1.65, (top-bottom)/2)))

    def stairs(lane, count, rise, tread):
        platform(lane, 0, start, edge, 0.)
        for j in range(count):
            x0 = edge+j*tread
            platform(lane, j+1, x0, end if j == count-1 else x0+tread, (j+1)*rise)

    platform(0, 0, start, end, 0.)
    peak = .8*math.tan(math.radians(6.))
    platform(1, 0, start, .95, 0.)
    _panel(world, "ramp_hard_1_up", LANE_SPACING, .95, 1.75, 0., peak)
    _panel(world, "ramp_hard_1_down", LANE_SPACING, 1.75, 2.55, peak, 0.)
    platform(1, 1, 2.55, end, 0.)
    stairs(2, 1, .04, 0.)
    stairs(3, 1, .08, 0.)
    platform(4, 0, start, edge, .08)
    platform(4, 1, edge, end, 0.)
    platform(5, 0, start, .95, 0.)
    x = np.linspace(.95, 1.95, 6)
    h = np.r_[0., np.random.default_rng(seed).uniform(.004, .024, 4), 0.]
    for j in range(len(x)-1):
        _panel(world, f"ripple_hard_5_{j}", 5*LANE_SPACING, x[j], x[j+1], h[j], h[j+1])
    _panel(world, "ramp_hard_5_up", 5*LANE_SPACING, 1.95, 2.75, 0., peak)
    platform(5, 1, 2.75, 3.25, peak)
    platform(5, 2, 3.25, end, peak+.06)
    stairs(6, 1, .11, 0.)
    stairs(7, 2, .08, .55)
    platform(8, 0, start, edge, 0.)
    platform(8, 1, edge, edge+HARD_GAP_WIDTH, HARD_VOID_FLOOR_M)
    platform(8, 2, edge+HARD_GAP_WIDTH, end, 0.)
    stairs(9, 1, .14, 0.)
    stairs(10, 3, .10, .50)


def _road(asset, world, cfg):
    from .terrain_surface import add_profile

    # Independent worlds share the geometry; a reset chooses the lane's y-coordinate.
    lanes = ([("flat", 4., .03), ("ramp", 4., .03), ("ramp", 6., .03), ("ramp", 8., .03),
              ("step", 4., .02), ("step", 4., .04), ("step", 4., .06), ("ripple", 4., .03),
              ("compound", 4., .03), ("compound", 6., .04), ("compound", 8., .06)]
             if cfg.kind == "course" else [(cfg.kind, cfg.slope_degrees, cfg.step_height_m)])
    rng = np.random.default_rng(cfg.seed)
    for i, (kind, degrees, height) in enumerate(lanes):
        y = i*LANE_SPACING
        if kind in ("ramp", "compound"):
            peak = .7*math.tan(math.radians(abs(degrees)))
            rising = degrees >= 0
            x, z = ((.7, 1.4, 2.1), (0., peak, 0.)) if rising else ((-2., .7, 1.4), (peak, peak, 0.))
            first = f"ramp_up_{i}" if rising else f"ramp_pad_{i}"
            if cfg.surface_model == "heightfield":
                add_profile(asset, world, first if rising else f"ramp_down_{i}", y, x, z)
            else:
                _panel(world, first, y, x[0], x[1], z[0], z[1])
                _panel(world, f"ramp_down_{i}", y, x[1], x[2], z[1], z[2])
        if kind in ("step", "compound"):
            ET.SubElement(world, "geom", name=f"platform_{i}", type="box", group="0",
                          pos=_numbers(((STEP_START+STEP_END)/2, y, height/2)),
                          size=_numbers(((STEP_END-STEP_START)/2, 1.65, height/2)))
        if kind == "ripple":
            x = np.linspace(.6, 3.6, 16)
            h = np.r_[0., rng.uniform(.002, .024, len(x)-2), 0.]
            if cfg.surface_model == "heightfield":
                add_profile(asset, world, f"ripple_{i}", y, x, h)
            else:
                for j in range(len(x)-1):
                    _panel(world, f"ripple_{i}_{j}", y, x[j], x[j+1], h[j], h[j+1])


def scene_xml(terrain="flat", *, seed=0, for_warp=False):
    cfg = terrain if isinstance(terrain, TerrainConfig) else TerrainConfig("course" if terrain=="mixed" else terrain, seed=seed)
    root, original_scene = _source("robot.xml", ROBOT_SHA), _source("scene.xml", SCENE_SHA)
    bodies = root.find("worldbody")
    for body in bodies.iter("body"):
        for geom in list(body.findall("geom")):
            if geom.get("class") == "visual":
                body.remove(geom)
        if body.get("name") in {f"{leg}_foot" for leg in LEGS}:
            wheel = body.find("geom[@type='cylinder']")
            if wheel is None or not np.array_equal(np.fromstring(wheel.get("size"), sep=" "), [WHEEL_RADIUS, HALF_WIDTH]):
                raise ValueError("Vendor wheel cylinder changed")
            wheel.set("name", body.get("name")+"_collision")
    # The 66-ray origin is inside the simplified forward cover. Separate that
    # single boresight enclosure for optical filtering. Contact masks, masses,
    # and the legacy four-ray visibility remain identical.
    cover = bodies.find("./body[@name='base_link']/geom[@pos='0.35 0 0']")
    if cover is None or cover.get("type") != "box" or cover.get("class") != "collision":
        raise ValueError("Expected the vendor forward cover around the depth mount")
    cover.set("group", "4")
    asset = root.find("asset")
    asset.clear()  # Drop visual meshes; the terrain profiles populate this element.
    del root.find("compiler").attrib["meshdir"]
    # The physics/observation bridge reads floating-base IMU and encoders explicitly.
    # Avoid vendor torque/accelerometer/privileged channels and their work at 500 Hz.
    root.remove(root.find("sensor"))
    floor = None
    if cfg.kind == "hard_course":
        _hard_road(bodies, cfg.seed)
    else:
        floor = original_scene.find("./worldbody/geom[@name='floor']")
        floor.attrib.pop("material")
        floor.set("group", "0")
        bodies.insert(0, floor)
        _road(asset, bodies, cfg)
    if cfg.origin_y_m:
        # A frame-origin experiment must move static geometry before compilation
        # so CPU collision trees and Warp's cached world-geom poses both move.
        for geom in bodies.findall("geom"):
            pos = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
            pos[1] += cfg.origin_y_m
            geom.set("pos", _numbers(pos))
    if cfg.course_anchor:
        if cfg.kind not in ("course", "hard_course"):
            raise ValueError("A course frame is only applicable to a multilane course")
        # Keep all existing geom IDs: floor, course panels, then the original
        # robot tree. The prescribed zero-mass body carries no degrees of freedom.
        panels = [g for g in bodies.findall("geom") if g is not floor]
        anchor = ET.Element("body", name="course_frame", mocap="true")
        ET.SubElement(anchor, "inertial", mass="0", diaginertia="0 0 0", pos="0 0 0")
        bodies.insert(int(floor is not None), anchor)
        for g in panels:
            bodies.remove(g)
            anchor.append(g)
    option = root.find("option")
    option.set("timestep", ".002")
    # Both engines use single-point contacts for convex pairs. MJWarp requires
    # the native-CCD flag cleared on upload, but implements its own GJK/EPA.
    # On CPU keep MuJoCo's native GJK so edge depths match the device.
    flag = ET.SubElement(option, "flag", multiccd="disable")
    if for_warp:
        flag.set("nativeccd", "disable")
    return ET.tostring(root, encoding="unicode")


def make_model(terrain="flat", *, seed=0, for_warp=False):
    model = mj.MjModel.from_xml_string(scene_xml(terrain, seed=seed, for_warp=for_warp))
    model_ids(model)
    return model


@dataclasses.dataclass(frozen=True)
class ModelIds:
    base_body: int
    wheel_geoms: tuple[int, ...]
    terrain_geoms: tuple[int, ...]
    platform_geoms: tuple[int, ...]


_IDS = weakref.WeakKeyDictionary()


def model_ids(model):
    cached = _IDS.get(model)
    if cached is not None:
        return cached
    # Only unactuated terrain rocks may follow the D1's 16 joints.
    rocks = set()
    for j in range(17, model.njnt):
        b = model.jnt_bodyid[j]
        g = model.body_geomadr[b]
        if (model.jnt_type[j] != mj.mjtJoint.mjJNT_FREE or model.body_geomnum[b] != 1
                or model.geom_group[g] != 0 or not model.geom(g).name.startswith("rock_")):
            raise ValueError("Unexpected dynamic terrain joint")
        rocks.add(int(b))
    n = len(rocks)
    if (model.nq, model.nv, model.nu) != (23+7*n, 22+6*n, 16):
        raise ValueError("Unexpected generalized coordinates, velocities or motor count")
    for i, name in enumerate(JOINTS):
        j = model.joint(name).id
        if (model.jnt_qposadr[j], model.jnt_dofadr[j], model.actuator_trnid[i, 0],
                model.actuator_gear[i, 0]) != (7+i, 6+i, j, 1.):
            raise ValueError("Unexpected motor index/sign for "+name)
    wheels = tuple(model.geom(f"{leg}_foot_collision").id for leg in LEGS)
    # The world floor and prescribed course panels belong to collision group 0.
    # Robot collision geometry uses groups 3 and 4.
    terrain = tuple(int(i) for i in np.flatnonzero(model.geom_group == 0))
    # Native 3.12 gives the prescribed course frame its own weld group.
    weld = model.body_weldid[model.geom_bodyid[list(terrain)]]
    if any(i and model.body_mocapid[i] < 0 and i not in rocks for i in weld):
        raise ValueError("A terrain geometry is attached to a dynamic body")
    platforms = tuple(i for i in terrain if model.geom(i).name.startswith("platform_"))
    value = ModelIds(model.body("base_link").id, wheels, terrain, platforms)
    _IDS[model] = value
    return value


def initial_qpos(model, lane=0, *, x_start=0.):
    q = model.qpos0.copy()
    q[7:23] = np.tile([0., .8, -1.5, 0.], 4)
    q[0], q[1] = x_start, LANE_SPACING*lane
    d = mj.MjData(model)
    d.qpos[:] = q
    mj.mj_forward(model, d)
    gap = cpu_wheel_clearance(model, d)
    # Start the first wheel 2 mm clear, in exactly the same pose for CPU and GPU.
    q[2] += .002 - gap.min()
    return q


def cpu_contacts(model, data):
    """Active wheel/terrain constraint flags, non-wheel/terrain flag, and min signed contact distance."""
    ids = model_ids(model)
    flags = np.zeros(4, dtype=bool)
    illegal, minimum = False, 0.
    for item in data.contact:
        if item.efc_address < 0:
            continue
        a, b = item.geom
        if (a in ids.terrain_geoms) == (b in ids.terrain_geoms):
            continue
        other = int(b if a in ids.terrain_geoms else a)
        minimum = min(minimum, float(item.dist))
        if other in ids.wheel_geoms:
            flags[ids.wheel_geoms.index(other)] = True
        else:
            illegal = True
    return flags, illegal, minimum


def _cpu_cast(model, data, origins, directions, *, include_robot, include_mount=True):
    group = np.array([1, 0, 0, int(include_robot), int(include_robot and include_mount), 0], dtype=np.uint8)
    dist, hit = np.empty(len(origins)), np.empty(len(origins), dtype=np.int32)
    for i in range(len(origins)):
        dist[i] = mj.mj_ray(model, data, origins[i], directions[i], group, True, -1, hit[i:i+1])
    return dist, hit


def cpu_rays(model, data):
    ids = model_ids(model)
    R = data.xmat[ids.base_body].reshape(3, 3)
    pos = data.xpos[ids.base_body] + RAY_ORIGINS @ R.T
    dist, hit = _cpu_cast(model, data, pos, RAY_DIRECTIONS @ R.T, include_robot=True)
    return np.where((dist >= 0) & (dist < RAY_MAX) & np.isin(hit, ids.terrain_geoms), dist, RAY_MAX)


def cpu_depth_rays(model, data):
    """The front depth fan. A self-hit or out-of-range return is DEPTH_MAX."""
    ids = model_ids(model)
    rotation = data.xmat[ids.base_body].reshape(3, 3)
    origin = data.xpos[ids.base_body] + np.asarray(DEPTH_ORIGIN) @ rotation.T
    directions = np.asarray(DEPTH_DIRECTIONS) @ rotation.T
    ranges, hits = _cpu_cast(model, data, np.broadcast_to(origin, directions.shape), directions,
                             include_robot=True, include_mount=False)
    valid = (ranges >= DEPTH_MIN) & (ranges < DEPTH_MAX) & np.isin(hits, ids.terrain_geoms)
    return np.where(valid, ranges, DEPTH_MAX)


def cpu_critic_elevation(model, data):
    """Privileged 15-by-7 terrain heights in the base-heading frame for training diagnostics."""
    base = model_ids(model).base_body
    forward = data.xmat[base].reshape(3, 3)[:2, 0].copy()
    forward /= max(np.linalg.norm(forward), 1e-6)
    left = np.array([-forward[1], forward[0]])
    position = data.xpos[base]
    xy = position[:2] + np.asarray(GRID_XY) @ np.stack((forward, left))
    return (_cpu_ground(model, data, xy, allow_misses=True) - position[2] + NOMINAL_HEIGHT).reshape(NX, NY)


def _cpu_ground(model, data, xy, *, allow_misses=False):
    starts = np.column_stack((xy, np.full(len(xy), 3.)))
    directions = np.zeros_like(starts)
    directions[:, 2] = -1
    dist, _ = _cpu_cast(model, data, starts, directions, include_robot=False)
    if not allow_misses and np.any(dist < 0):
        raise ValueError("Height probe missed terrain")
    return np.where(dist >= 0., starts[:, 2]-dist, np.nan)


def cpu_wheel_clearance(model, data):
    ids = list(model_ids(model).wheel_geoms)
    centers = data.geom_xpos[ids]
    axis_z = data.geom_xmat[ids, 8]
    extent = WHEEL_RADIUS*np.sqrt(np.maximum(0., 1.-axis_z**2)) + HALF_WIDTH*np.abs(axis_z)
    return centers[:, 2]-extent-_cpu_ground(model, data, centers[:, :2])


def cpu_ground_samples(model, data):
    base = model_ids(model).base_body
    points = data.xpos[base] + GROUND_OFFSETS @ data.xmat[base].reshape(3, 3).T
    return _cpu_ground(model, data, points[:, :2])
