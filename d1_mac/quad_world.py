"""Asymmetric cross-country terrain for D1, shared by native MuJoCo and WASM."""
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .d435 import install
from .mixed_scene import Course
from .step_env import assets


COURSES = {'quad_rocks': '松散石阵', 'quad_split': '左右错台',
           'quad_bank': '交替横坡', 'quad_cross': '复合越野道'}
GOALS = dict(quad_rocks=7.8, quad_split=8., quad_bank=8.6, quad_cross=20.6)
WIDTH = 4.4
UNIT = (1., 0., 0., 0.)


def _xml(pieces):
    root = ET.fromstring(assets.scene_xml('flat'))
    world = root.find('worldbody')
    world.remove(world.find("geom[@name='floor']"))
    ET.SubElement(ET.SubElement(root, 'sensor'), 'accelerometer', name='trunk_accel', site='trunk_imu')

    def vec(v):
        return ' '.join(map(str, v))

    for g in pieces:
        pose = dict(pos=vec(g['pos']), quat=vec(g['quat']))
        args = dict(name=g['name'], type=g['type'], size=vec(g['size']), group='0')
        if g['dynamic']:
            # Appending the free bodies after base_link leaves all motor indices intact.
            body = ET.SubElement(world, 'body', name=g['name'], **pose)
            ET.SubElement(body, 'freejoint')
            ET.SubElement(body, 'geom', **args, mass=str(g['mass']), friction=vec(g['friction']))
        else:
            ET.SubElement(world, 'geom', **args, **pose)
    install(root)
    return ET.tostring(root, encoding='unicode')


def course(name, layout=0):
    """All positions are metres. Pieces use MuJoCo half-sizes and wxyz quaternions."""
    if name not in COURSES:
        raise ValueError(name)
    rng = np.random.default_rng(layout)
    goal = GOALS[name]
    cross = name == 'quad_cross'
    sign = -1 if layout%2 else 1
    difficulty = (0, -1, 1)[layout%3]

    def jitter(limit):
        return float(rng.uniform(-limit, limit)) if layout else 0.

    pieces = []
    segments = [dict(x=0., name='起步')]

    def box(tag, pos, size, quat=UNIT, **extra):
        pieces.append(dict(name=tag, type='box', pos=list(pos), size=list(size),
                           quat=list(quat), dynamic=bool(extra), **extra))

    def road(tag, a, b, angle=0.):
        # Rotate about the top centre line so the bank does not lift the road.
        d = .09
        box(tag, ((a+b)/2, d*math.sin(angle), -d*math.cos(angle)),
            ((b-a)/2, WIDTH/(2*math.cos(angle)), d),
            (math.cos(angle/2), math.sin(angle/2), 0., 0.))

    if cross or name == 'quad_bank':
        start = 13.60 if cross else 1.60
        road('floor', -3., start)
        # Four alternating crests, each reached and left over a half sine.
        # Finite strips keep both collision and the depth camera on one surface.
        for i in range(48):
            a = start+.12*i
            angle = math.radians(7.+1.4*difficulty+jitter(.5))*sign*math.sin(math.pi*i/12)
            road(f'bank_{i}', a, a+.12, angle)
        road('runout', start+.12*48, goal+2.)
        segments.append(dict(x=start, name='交替横坡'))
        end = start+.12*48
    else:
        road('floor', -3., goal+2.)
        end = 6.95

    if cross or name == 'quad_split':
        start = 7.55 if cross else 1.90
        segments.append(dict(x=start-.15, name='左右错台'))
        for i, nominal in enumerate((.045, .052, .056, .064)):
            side = sign*(-1)**i
            a = start+i*1.38+jitter(.085)
            length = .77+jitter(.08)
            height = min(.07, max(.04, nominal+.006*difficulty+jitter(.002)))
            box(f'split_{i}', (a+length/2, side*WIDTH/4, height/2),
                (length/2, WIDTH/4, height/2))
            if i >= 2:
                other = height*(.38+jitter(.08))
                box(f'low_{i}', (a+length/2+.09, -side*WIDTH/4, other/2),
                    (length/2, WIDTH/4, other/2))

    if cross or name == 'quad_rocks':
        segments.append(dict(x=1.55, name='松散石阵'))
        # Independent rectangular stone proxies, with variable aspect, mass,
        # orientation and wheel-track offset. No weld, spring or pose correction.
        for i, nominal in enumerate((.043, .048, .051, .046, .054, .056)):
            side = sign*(-1)**i
            x = 1.89+.87*i+jitter(.105)
            y = side*(.22+jitter(.025))
            z = min(.06, max(.04, nominal+.005*difficulty+jitter(.002)))/2
            a = .085+.012*(i%3)+jitter(.009)
            b = .068+.010*(i%2)+jitter(.006)
            yaw = side*(.15+.095*(i%4)+jitter(.16))
            box(f'rock_{i}', (x, y, z+.001), (a, b, z),
                (math.cos(yaw/2), 0., 0., math.sin(yaw/2)),
                mass=8*a*b*z*(1950+jitter(250)), friction=[.85, .005, .0001])

    segments.append(dict(x=end, name='驶出'))
    world = Course(mj.MjModel.from_xml_string(_xml(pieces)), [(-3., 0.), (goal+2., 0.)], [], True)
    world.width, world.goal, world.pieces = WIDTH, goal, pieces
    world.boxes, world.segments = [], sorted(segments, key=lambda s:s['x'])
    return world
