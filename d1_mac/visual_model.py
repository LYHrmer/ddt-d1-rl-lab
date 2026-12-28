"""D1 with vendor meshes, used by Sail training and native replay."""
import os
import xml.etree.ElementTree as ET

import mujoco as mj

from d1_gpu_lab import assets
from .fetch_meshes import mesh_dir, verify_meshes


def make_visual_model(*, d435=False, terrain=None) -> mj.MjModel:
    """Add the vendor's mesh mounts to the flat D1 model.

    For MuJoCo rendering, set opt.geomgroup[:] = (1, 0, 1, 0, 0, 0) on an
    mj.MjvOption to show the floor and the meshes and hide collision shapes.
    Set opt.sitegroup[:] = 0 to also hide the IMU marker.
    Mesh vertices in MjModel are recentered. Apply data.geom_xmat/geom_xpos
    after mj_forward when drawing them outside MuJoCo.
    """
    os.environ.setdefault("D1_MJCF_DIR", str(mesh_dir().parent))
    verify_meshes()
    scene = ET.fromstring(assets.scene_xml("flat"))
    vendor = assets._source("robot.xml", assets.ROBOT_SHA)
    scene.find("compiler").set("meshdir", str(mesh_dir().resolve()))
    scene.find("asset").extend(vendor.findall("./asset/mesh"))

    # Preserve every local pose, including the mirrored mounts on the base.
    bodies = {b.attrib["name"]: b for b in scene.find("worldbody").iter("body")}
    for source in vendor.find("worldbody").iter("body"):
        name = source.attrib["name"]
        for i, geom in enumerate(source.findall("./geom[@class='visual']")):
            geom.attrib.update(name=f"visual_{name}_{i}", group="2", density="0",
                               contype="0", conaffinity="0")
            bodies[name].append(geom)

    if d435:
        from .d435 import install
        from .d435_visual import visuals
        install(scene)
        visuals(scene)
    if terrain is not None:
        terrain(scene)
    model = mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
    assets.model_ids(model)
    return model
