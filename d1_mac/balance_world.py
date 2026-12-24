"""Long mixed tracks shared by the MuJoCo evaluator and browser."""
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .d435 import install
from .mixed_scene import Course
from .step_env import assets


COURSES = {'fusion_trail': '碎石波浪道', 'fusion_ridge': '起伏山脊道'}
WIDTH = 5.6


def course(name, layout=0):
    """Generate a route profile and solid panels. Markers are UI data only."""
    if name not in COURSES:
        raise ValueError(name)
    ridge = name == 'fusion_ridge'
    rng = np.random.default_rng(layout)

    def jitter(limit):
        return float(rng.uniform(-limit, limit)) if layout else 0.

    boxes = []
    side = -1 if layout % 2 else 1
    for centre in ((5.50, 8.65, 11.80) if ridge else (5.50, 8.65)):
        h = .25+jitter(.024)
        boxes.append(dict(x=centre+jitter(.14), y=side*(.19+jitter(.035)), z=h,
                          hx=.145+jitter(.015), hy=.275+jitter(.020), hz=h))
        side *= -1

    profile = [(-3., 0.)]
    segments = [dict(x=0., name='高速直道'),
                dict(x=4., name='三箱交错' if ridge else '双箱绕行')]

    def add(start, label, offsets):
        segments.append(dict(x=start, name=label))
        profile.append((start, 0.))
        profile.extend((round(start+x, 6), z) for x, z in offsets)

    def gravel(start):
        heights = (.008, .013, .006, .018, .009, .015, .004, .007, .014, .005)
        add(start, '碎石路', [(.1*i, z+jitter(.003)) for i, z in enumerate(heights, 1)]
            + [(1.1, 0.)])

    def waves(start, cycles):
        h = .022+jitter(.003)
        add(start, '连续波浪', [(.15*i, h*math.sin(math.pi*i/6))
                                for i in range(1, 12*cycles)]+[(1.8*cycles, 0.)])

    def bumps(start):
        h = .024+jitter(.002)
        add(start, '双减速带', [(.18, h), (.32, h), (.50, 0.),
                               (1.14, 0.), (1.32, h), (1.46, h), (1.64, 0.)])

    def hollow(start):
        h = -.058+jitter(.006)
        add(start, '下凹路', [(.86, h), (1.32, h), (2.18, 0.)])

    def hill(start, grade, run, top):
        h = run*math.tan(math.radians(grade+jitter(.35)))
        add(start, f'{grade}°坡道', [(run, h), (run+top, h), (2*run+top, 0.)])

    if ridge:
        gravel(14.05)
        hill(15.35, 5.5, 1.30, .25)
        hollow(18.55)
        bumps(21.10)
        waves(23.05, 3)
        gravel(28.80)
        hill(30.40, 4, 1.75, .30)
        first, mm = 35.20, 70
    else:
        gravel(10.90)
        waves(12.30, 2)
        bumps(16.35)
        hollow(18.55)
        hill(21.35, 3, 1.75, .35)
        gravel(25.25)
        hill(26.55, 4, .75, .15)
        first, mm = 29.20, 80

    goal = round(first+1.7, 2)
    x = first+jitter(.08)
    edges = []
    segments.append(dict(x=x, name=f'四级{mm//10}cm台阶'))
    for i in range(4):
        if i:
            x += .30+jitter(.018)
        edge = (x, (i+1)*mm/1000)
        profile.extend([(x, i*mm/1000), edge])
        edges.append(edge)
    profile.append((round(goal+3.65, 2), edges[-1][1]))
    segments.append(dict(x=x+.3, name='终点平台'))

    root = ET.fromstring(assets.scene_xml('flat'))
    world = root.find('worldbody')
    world.find("geom[@name='floor']").set('pos', '0 0 -1')
    ET.SubElement(ET.SubElement(root, 'sensor'), 'accelerometer', name='trunk_accel', site='trunk_imu')
    level = -1
    for i, ((a, h), (b, k)) in enumerate(zip(profile, profile[1:])):
        if a == b:
            level += 1
            continue
        tag = f'ground_{i}' if level < 0 else f'platform_{level}'
        assets._panel(world, tag, 0., a, b, h, k)
        # The stock panel helper builds a 3.3 m lane. Only change its breadth.
        panel = world[-1]
        length, _, thickness = panel.get('size').split()
        panel.set('size', f'{length} {WIDTH/2} {thickness}')
    for i, box in enumerate(boxes):
        ET.SubElement(world, 'geom', name=f'barrier_{i}', type='box', group='0',
                      pos='{x} {y} {z}'.format(**box), size='{hx} {hy} {hz}'.format(**box))
    install(root)
    result = Course(mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode')),
                    profile, edges, True)
    result.width, result.goal = WIDTH, goal
    result.boxes, result.segments = boxes, segments
    return result
