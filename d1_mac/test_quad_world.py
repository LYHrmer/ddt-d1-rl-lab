"""Native camera, wheel tracks, free-body order and static terrain checks."""
import json
import math
from types import SimpleNamespace
import unittest

import mujoco as mj
import numpy as np

from .d435 import Depth, OPTICAL
from .drive_server import Session
from .fusion_world import course as reference
from .quad_world import COURSES, WIDTH, _xml, course
from .step_env import Plant, assets


def height(p, x, y):
    groups = np.array([1,0,0,0,0,0], np.uint8)
    hit = np.full(1, -1, np.int32)
    d = mj.mj_ray(p.m, p.d, np.array([x,y,1.]), np.array([0.,0.,-1.]), groups, True, -1, hit)
    if d < 0:
        raise AssertionError(f'Gap in the road at {(x,y)}')
    return 1.-d


class QuadWorldTests(unittest.TestCase):
    def test_layouts_are_reproducible_and_have_a_flat_start(self):
        self.assertGreaterEqual(WIDTH, 4.)
        with self.assertRaises(ValueError):
            course('unknown')
        for name in COURSES:
            w = course(name, 37)
            p = Plant(w.model)
            self.assertEqual(w.pieces, course(name, 37).pieces)
            self.assertNotEqual(w.pieces, course(name, 38).pieces)
            self.assertEqual(w.boxes, [])
            self.assertEqual(w.edges, [])
            self.assertEqual(w.segments, sorted(w.segments, key=lambda v:v['x']))
            self.assertLess(w.segments[-1]['x'], w.goal)
            for x in (0., 1.49, w.goal):
                for y in (-.22,.22):
                    self.assertAlmostEqual(height(p, x, y), 0., places=6)
            for g in w.pieces:
                i = p.m.geom(g['name']).id
                self.assertIn(i, p.ids.terrain_geoms)
                np.testing.assert_allclose(p.d.geom_xpos[i], g['pos'], atol=1e-10)
                np.testing.assert_allclose(p.m.geom_size[i], g['size'])
                rotation = np.empty(9)
                mj.mju_quat2Mat(rotation, np.array(g['quat']))
                np.testing.assert_allclose(p.d.geom_xmat[i], rotation, atol=1e-10)
            json.dumps(w.pieces, allow_nan=False)

    def test_rocks_leave_the_robot_and_camera_layout_intact(self):
        old = Plant(reference().model)
        w = course('quad_rocks')
        p = Plant(w.model)
        self.assertEqual((p.m.nq,p.m.nv,p.m.nu), (65,58,16))
        np.testing.assert_allclose(p.d.qpos[:23], old.d.qpos, atol=1e-10)
        for attr in ('xpos', 'xmat'):
            np.testing.assert_allclose(getattr(p.d.cam(OPTICAL), attr),
                                       getattr(old.d.cam(OPTICAL), attr), atol=1e-10)
        rocks = [g for g in w.pieces if g['dynamic']]
        for i, g in enumerate(rocks):
            body = p.m.body(g['name']).id
            j = p.m.body_jntadr[body]
            self.assertEqual(p.m.jnt_type[j], mj.mjtJoint.mjJNT_FREE)
            self.assertEqual(p.m.jnt_qposadr[j], 23+7*i)
            self.assertEqual(p.m.jnt_dofadr[j], 22+6*i)
            self.assertAlmostEqual(p.m.body_mass[body], g['mass'])
            y = p.d.geom_xpos[p.w[i%2],1]
            self.assertAlmostEqual(height(p, g['pos'][0], y), g['pos'][2]+g['size'][2])
            self.assertTrue(.04 <= 2*g['size'][2] <= .06)
        depth = Depth()
        image = depth.read(p.m, p.d)
        self.assertTrue(np.any((depth.hits==p.m.geom('rock_0').id) & (image.ravel()>0)))
        # A free rock's velocity must not enter the wheel encoder channels.
        before = p.base_obs(.6)
        p.d.qvel[22:28] = [1., .1, .2, 0., 3., .3]
        np.testing.assert_array_equal(p.base_obs(.6), before)
        p.advance(0., np.zeros(6))
        self.assertGreater(p.d.qpos[23], p.rest[23]+.01)
        self.assertGreater(np.linalg.norm(p.d.qpos[26:30]-p.rest[26:30]), .01)
        p.reset(0.)
        np.testing.assert_array_equal(p.d.qpos, p.rest)

    def test_non_terrain_free_bodies_are_still_rejected(self):
        pieces = course('quad_rocks').pieces
        pieces[-1]['name'] = 'unrelated_body'
        with self.assertRaises(ValueError):
            assets.model_ids(mj.MjModel.from_xml_string(_xml(pieces)))

    def test_rolling_front_wheel_moves_a_loose_stone(self):
        p = Plant(course('quad_rocks').model)
        p.reset(1.45)
        p.d.qvel[0] = .6
        p.d.qvel[9:22:4] = .6/assets.WHEEL_RADIUS
        wheel = p.w[0]
        rock = p.m.geom('rock_0').id
        initial = p.d.geom_xpos[rock,:2].copy()
        contact = []

        def record(plant, action):
            for c in plant.d.contact:
                if wheel in c.geom and rock in c.geom and c.efc_address >= 0:
                    contact.append(plant.d.time)

        observer = SimpleNamespace(record=record)
        for _ in range(40):
            p.advance(.43, np.zeros(6), observer)
        self.assertTrue(contact)
        self.assertGreater(np.linalg.norm(p.d.geom_xpos[rock,:2]-initial), .001)

    def test_alternating_split_elevations_and_bank_angles(self):
        for layout in (0,1,2):
            split = course('quad_split', layout)
            p = Plant(split.model)
            for i, block in enumerate(g for g in split.pieces if g['name'].startswith('split_')):
                x = block['pos'][0]
                side = (-1)**(layout+i)
                high = height(p, x, side*.22)
                low = height(p, x, -side*.22)
                self.assertTrue(.0399 < high < .0701)
                self.assertLess(low, high)
                self.assertEqual(low>1e-6, i>=2)
            p = Plant(course('quad_bank', layout).model)
            for i in range(4):
                x = 1.60+.12*(6.5+12*i)
                slope = (height(p, x, .22)-height(p, x, -.22))/.44
                deg = math.degrees(math.atan(slope))*(-1)**(layout+i)
                self.assertTrue(5. <= deg <= 9.)

    def test_snapshot_keeps_free_rocks_out_of_the_robot_pose(self):
        s = Session('quad_cross', quad=False)
        s.command(dict(speed=.6), 0.)
        s.step(0.)
        snap = s.snapshot()
        self.assertEqual(snap['pieces'], s.world.pieces)
        self.assertEqual(len(snap['rocks']), 6)
        for g, pose in zip(snap['rocks'], s.p.d.qpos[23:].reshape(-1,7), strict=True):
            np.testing.assert_allclose(g['pos']+g['quat'], pose)
        json.dumps(snap, allow_nan=False)
