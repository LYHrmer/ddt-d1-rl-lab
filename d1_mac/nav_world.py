"""Static concourse for point navigation. All dimensions are in metres."""
import xml.etree.ElementTree as ET

import mujoco as mj
from d1_gpu_lab import assets

from .d435 import install
from .mixed_scene import Course


def layout():
    """Single source for the planning map, visual scene and collision boxes."""
    def box(kind, x, y, hx, hy, height):
        return dict(kind=kind, x=x, y=y, z=height/2, hx=hx, hy=hy, hz=height/2)

    boxes = [box('wall', 8., y, 11., .08, .65) for y in (-6.92, 6.92)]
    boxes += [box('wall', x, 0., .08, 6.84, .65) for x in (-2.92, 18.92)]
    boxes += [box('pillar', x, y, .42, .42, 2.4)
              for x in (1.1, 6.8, 14.3) for y in (-4., 4.)]
    boxes.append(box('desk', 5., 0., 1.3, 1., 1.05))
    boxes += [box('gate', 10., y, .65, .26, .95) for y in (-5.4, -1.75, 1.75, 5.4)]
    return boxes


def course():
    root = ET.fromstring(assets.scene_xml('flat'))
    world = root.find('worldbody')
    world.find("geom[@name='floor']").set('pos', '0 0 -1')
    ET.SubElement(ET.SubElement(root, 'sensor'), 'accelerometer',
                  name='trunk_accel', site='trunk_imu')
    # Specify the full floor here. The usual straight driving strip is too narrow.
    ET.SubElement(world, 'geom', name='ground_0', type='box', group='0',
                  pos='8 0 -.07', size='11 7 .07')
    boxes = layout()
    for i, b in enumerate(boxes):
        ET.SubElement(world, 'geom', name=f'barrier_{i}', type='box', group='0',
                      pos='{x} {y} {z}'.format(**b), size='{hx} {hy} {hz}'.format(**b))
    install(root)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    result = Course(model, [(-3., 0.), (19., 0.)], [], d435=True)
    result.width = 14.
    result.boxes = boxes
    return result
