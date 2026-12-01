"""The development course with the 30 mm platform translated 80 mm towards the start."""
import hashlib
from types import FunctionType
from xml.etree import ElementTree as ET

import numpy as np

from tools91.launch91 import require
from tools111 import course as original
from tools116.score import lidar_effects as original_lidar_effects


LAYOUT = "development"
STEP_START_M = 5.04
STEP_WIDTH_M = .76
STEP_HEIGHT_M = .03
# R111 development ridge and ripple on the 89 by 551 grid, in MuJoCo's float32 storage order.
HEIGHTFIELD_SHA256 = "8e1ae06ceec67c7fcdbe580084d38fe454892a4c5285789b45c784b8893f61fb"


def step_bounds(layout=LAYOUT):
    require(layout == LAYOUT, "R119 uses the original development ridge and ripple")
    return STEP_START_M, STEP_START_M + STEP_WIDTH_M


def _bind(function, **bindings):
    """Give frozen bytecode private globals, including any nested geometry lookups named by the caller."""
    require(bindings.keys() <= set(function.__code__.co_names), "missing geometry lookup in frozen code")
    namespace = {**function.__globals__, **bindings}
    bound = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound


def _terrain_functions(bounds):
    return (_bind(original.ground, step_bounds=bounds),
            _bind(original.score, step_bounds=bounds),
            _bind(original_lidar_effects, step_bounds=bounds))


ground, _score, lidar_effects = _terrain_functions(step_bounds)


def score(trace, layout=LAYOUT):
    step_bounds(layout)
    return _score(trace, layout)


def bind_drive(drive):
    """Bind contact limits and fall clearance to the translated box in the native R111 drive loop."""
    return _bind(drive, step_bounds=step_bounds, ground=ground)


def make_scene(directory, layout=LAYOUT):
    start, end = step_bounds(layout)
    path = original.make_scene(directory, layout)
    tree = ET.parse(path)
    platform, = tree.findall("./worldbody/geom[@name='platform111']")
    center, y, z = platform.attrib["pos"].split()
    old_start, old_end = original.step_bounds(layout)
    require(platform.get("type") == "box" and float(center) == (old_start + old_end) / 2,
            "unexpected original platform")
    platform.set("pos", f"{(start + end) / 2} {y} {z}")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path


def install_heightfield(model, layout=LAYOUT):
    step_bounds(layout)
    original.install_heightfield(model, layout)


def native_geometry(model):
    """Read the stationary platform and original height grid directly from the installed native model."""
    platform = model.geom("platform111").id
    center, half = model.geom_pos[platform], model.geom_size[platform]
    require(model.geom_bodyid[platform] == 0, "platform must be fixed to the world")
    np.testing.assert_array_equal(model.geom_quat[platform], [1., 0., 0., 0.])
    np.testing.assert_array_equal(center[1:], [0., STEP_HEIGHT_M / 2])
    np.testing.assert_allclose(half, [STEP_WIDTH_M / 2, 1.4, STEP_HEIGHT_M / 2], atol=1e-14, rtol=0.)
    bounds = [float(center[0] - half[0]), float(center[0] + half[0])]
    np.testing.assert_array_equal(bounds, step_bounds())
    require(model.nhfield == 1 and model.hfield_nrow[0] == len(original.Y_GRID)
            and model.hfield_ncol[0] == len(original.X_GRID), "different heightfield grid")
    field = np.asarray(model.hfield_data, dtype="<f4")
    checksum = hashlib.sha256(field.tobytes()).hexdigest()
    require(checksum == HEIGHTFIELD_SHA256, "different development ridge or ripple")
    return dict(platform_bounds_m=bounds, platform_height_m=float(2 * half[2]),
                platform_center_m=center.tolist(), platform_half_size_m=half.tolist(),
                heightfield_sha256=checksum)
