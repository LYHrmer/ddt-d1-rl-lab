"""Physical D1 circuit. Ground truth here is for rendering and scoring only."""
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .d435 import install
from .mixed_scene import Course
from .step_env import assets


GOAL = 16.35
HORIZON = 45.
HOLDOUT = tuple(range(28701,28717))


def course(layout=0,*,rise=.05,overlap=False,hurdle=None):
    """Two alternating barriers, short irregular panels, a ramp, then four steps."""
    rng = np.random.default_rng(layout)

    def jitter(size):
        return float(rng.uniform(-size,size)) if layout else 0.

    boxes = []
    if hurdle is not None:
        boxes.append(dict(x=2.50,y=0.,z=hurdle/2,hx=.020,hy=.82,hz=hurdle/2))
    direction = 1 if layout%2==0 else -1
    for centre in (5.50,8.65):
        h = .25+jitter(.024)
        boxes.append(dict(x=centre+jitter(.14),y=direction*(.19+jitter(.035)),z=h,
                          hx=.145+jitter(.015),hy=.275+jitter(.020),hz=h))
        direction *= -1

    rough = 8.20 if overlap else 10.90
    profile = [(-3.,0.),(rough,0.)]
    for i,h in enumerate((.007,.011,.005,.012,.009,.015,.008,.005),1):
        profile.append((rough+.1*i,h+jitter(.003)))
    ramp = .75*math.tan(math.radians(4.+jitter(1.)))
    profile.extend([(rough+.90,0.),(12.,0.),(12.75,ramp),(12.90,ramp),(13.65,0.)])
    first = 14.65+jitter(.08)
    edges = []
    x = first
    for i in range(4):
        if i:
            x += .30+jitter(.018)
        z = (i+1)*rise
        edges.append((x,z))
        profile.extend([(x,i*rise),(x,z)])
    profile.append((20.,edges[-1][1]))

    root = ET.fromstring(assets.scene_xml('flat'))
    world = root.find('worldbody')
    world.find("geom[@name='floor']").set('pos','0 0 -1')
    ET.SubElement(ET.SubElement(root,'sensor'),'accelerometer',name='trunk_accel',site='trunk_imu')
    # Same one-panel-per-interval convention as the WASM client. Adjacent
    # horizontal treads meet at a vertical face, with no floor underlay at z=0.
    level = -1
    for i,((a,h),(b,k)) in enumerate(zip(profile,profile[1:])):
        if a==b:
            level += 1
            continue
        name = f'ground_{i}' if level<0 else f'platform_{level}'
        assets._panel(world,name,0.,a,b,h,k)
    for i,box in enumerate(boxes):
        ET.SubElement(world,'geom',name=f'barrier_{i}',type='box',group='0',
                      pos='{x} {y} {z}'.format(**box),size='{hx} {hy} {hz}'.format(**box))
    install(root)
    result = Course(mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode')),
                    profile,edges,True)
    result.boxes = boxes
    return result
