"""D435 obstacle dimensions and landing visibility in a closed, level lane.

Use python -m unittest d1_mac.test_jump_vision. The --packets mode exports
the same physical scenes and D1 poses for the independent WASM ray test.
"""
import json
import sys
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from . import jump_vision
from .d435 import install
from .drive_server import Session
from .nav_world import box
from .step_env import DT, Plant, assets


def lane(obstacles):
    walls = [box('wall',x,0.,.05,2.,.8) for x in (-1.75,6.25)]
    walls += [box('wall',2.25,y,4.,.05,.8) for y in (-2.,2.)]
    return walls+obstacles


def plant(boxes):
    doc = ET.fromstring(assets.scene_xml('flat'))
    world = doc.find('worldbody')
    for b in boxes:
        ET.SubElement(world,'geom',type='box',group='0',
                      pos='{x} {y} {z}'.format(**b),size='{hx} {hy} {hz}'.format(**b))
    install(doc)
    return Plant(mj.MjModel.from_xml_string(ET.tostring(doc,encoding='unicode')))


def decision_poses():
    # Include the measured pitch, roll and suspension at t = 0.40 s, plus
    # longitudinal offsets spanning the independently varied approach.
    for speed in (.3,.4,.6,.8):
        session = Session('nav_hub')
        for i in range(20):
            session.command(dict(speed=speed),i*DT)
            session.step(i*DT)
        yield session.p.d.qpos.copy()


def observations(boxes,pose=None,near=None):
    p = plant(boxes)
    q = p.d.qpos.copy()
    poses = [q]
    if pose is not None:
        poses.append(pose)
        for x in (.12,.24):
            shifted = pose.copy()
            shifted[0] = x
            poses.append(shifted)
    if near is not None:
        shifted = q.copy()
        shifted[0] = near
        poses.append(shifted)
    frames = []
    for q in poses:
        p.d.qpos[:] = q
        mj.mj_forward(p.m,p.d)
        frames.append([q.tolist(),jump_vision.jump_vision(p)])
    return dict(boxes=boxes,frames=frames)


def cases():
    rng = np.random.default_rng(371381)
    poses = list(decision_poses())
    yield observations(lane([]))
    for height in (.015,.05,.11,.17):
        for blocked in (False,True):
            for i in range(12):
                x = (2.32,2.68,2.5)[i] if i<3 else rng.uniform(2.32,2.68)
                depth = .04 if i%2==0 else .32 if i==1 else rng.uniform(.04,.32)
                width = (.95,1.90,1.64)[i] if i<3 else rng.uniform(.95,1.90)
                y = 0. if i<3 else rng.uniform(-.10,.10)
                obstacles = [box('bar',x,y,depth/2,width/2,height)]
                if blocked:
                    obstacles.append(box('wall',x+.7,0.,.08,.75,.34))
                yield observations(lane(obstacles),poses[i%4],x-.74 if i==2 else None)


class VisionTests(unittest.TestCase):
    def test_dimensions_and_touchdown(self):
        for case in cases():
            if len(case['boxes'])==4:
                self.assertIsNone(case['frames'][0][1])
                continue
            bar = case['boxes'][4]
            for q,r in case['frames']:
                with self.subTest(bar=bar,pose=q[:3]):
                    self.assertIsNotNone(r)
                    distance = bar['x']-q[0]
                    self.assertAlmostEqual(r['front'],distance-bar['hx'],delta=.001)
                    self.assertAlmostEqual(r['height'],2*bar['hz'],delta=.001)
                    self.assertAlmostEqual(r['depth'],2*bar['hx'],delta=.018)
                    self.assertAlmostEqual(r['distance'],distance,delta=.010)
                    if distance<1.:
                        self.assertTrue(r['clipped'])
                        self.assertAlmostEqual(r['distance'],distance,delta=.001)
                    else:
                        self.assertFalse(r['clipped'])
                        self.assertAlmostEqual(r['width'],2*bar['hy'],delta=.006)
                        self.assertAlmostEqual(r['lateral'],bar['y'],delta=.004)
                    if len(case['boxes'])>5:
                        self.assertEqual(r['landing'],'blocked')
                    elif bar['hz']<.08 or distance<1.:
                        self.assertEqual(r['landing'],'clear')
                    else:
                        self.assertEqual(r['landing'],'unknown')

    def test_missing_floor_returns(self):
        p = plant(lane([box('bar',2.5,0.,.02,.82,.05)]))
        expose = jump_vision._expose

        def dropout(*args):
            z = expose(*args)
            z[z>2.45] = np.nan
            return z

        self.assertEqual(jump_vision.jump_vision(p)['landing'],'clear')
        with patch.object(jump_vision,'_expose',dropout):
            self.assertEqual(jump_vision.jump_vision(p)['landing'],'unknown')
        with patch.object(jump_vision,'_expose',lambda *a: np.full(a[-1].shape[:-1],np.nan)):
            self.assertIsNone(jump_vision.jump_vision(p))

    def test_missing_front_edge(self):
        p = plant(lane([box('bar',2.5,0.,.16,.82,.05)]))
        p.reset(1.76)
        self.assertIsNone(jump_vision.jump_vision(p))


if __name__=='__main__':
    if '--packets' in sys.argv:
        print(json.dumps(list(cases()),allow_nan=False))
    else:
        unittest.main()
