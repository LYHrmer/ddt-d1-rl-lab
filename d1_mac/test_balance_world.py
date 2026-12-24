"""Check the long-course preview geometry against native MuJoCo."""
import json
import unittest

import mujoco as mj
import numpy as np

from .balance_world import COURSES, course
from .drive_server import Session


class LongCourseTests(unittest.TestCase):
    def test_two_routes_and_four_real_risers(self):
        with self.assertRaises(ValueError):
            course('unknown')
        for name, n, mm in [('fusion_trail', 2, 80), ('fusion_ridge', 3, 70)]:
            with self.subTest(name=name):
                self.assertIn(name, COURSES)
                world = course(name)
                self.assertEqual(len(world.boxes), n)
                self.assertEqual(len(world.edges), 4)
                self.assertTrue(30. <= world.goal <= 44.)
                self.assertTrue(5. <= world.width <= 6.)
                self.assertGreater(world.profile[-1][0]-world.goal, 3.)
                self.assertGreater(world.goal-world.edges[-1][0], .60)
                self.assertLess(min(z for _, z in world.profile), -.05)
                self.assertLess(world.boxes[-1]['x']+2., world.segments[2]['x'])
                markers = [a['x'] for a in world.segments]
                self.assertEqual(markers, sorted(set(markers)))
                self.assertEqual(markers[0], 0.)
                self.assertLess(markers[-1], world.goal)
                self.assertEqual(markers[-2], world.edges[0][0])
                self.assertTrue(all(a['name'] for a in world.segments))
                json.dumps(world.segments, allow_nan=False)
                jumps = []
                for (a, h), (b, k) in zip(world.profile, world.profile[1:]):
                    self.assertLessEqual(a, b)
                    if a == b:
                        self.assertAlmostEqual(k-h, mm/1000)
                        jumps.append((b, k))
                self.assertEqual(jumps, world.edges)

    def test_seed_reproducibility_and_alternating_boxes(self):
        for name in COURSES:
            left = course(name, 32101)
            right = course(name, 32102)
            again = course(name, 32101)
            self.assertEqual(left.profile, again.profile)
            self.assertEqual(left.boxes, again.boxes)
            self.assertNotEqual(left.profile, right.profile)
            for i, box in enumerate(left.boxes):
                self.assertLess(box['y']*right.boxes[i]['y'], 0.)
                if i:
                    self.assertLess(box['y']*left.boxes[i-1]['y'], 0.)
                self.assertEqual(box['z'], box['hz'])
                self.assertEqual(left.ground(box['x']), 0.)
                geom = left.model.geom(f'barrier_{i}')
                np.testing.assert_allclose(geom.pos, [box[k] for k in ('x', 'y', 'z')])
                np.testing.assert_allclose(geom.size, [box[k] for k in ('hx', 'hy', 'hz')])

    def test_both_outer_lanes_match_the_rendered_profile(self):
        for name in COURSES:
            world = course(name)
            m = world.model
            data = mj.MjData(m)
            mj.mj_forward(m, data)
            for (a, h), (b, k) in zip(world.profile, world.profile[1:]):
                if b == a:
                    continue
                for u in (.1, .5, .9):
                    for y in (world.width/2-.02, -world.width/2+.02):
                        pos = np.array([a+(b-a)*u, y, 1.])
                        hit = np.full(1, -1, np.int32)
                        dist = mj.mj_ray(m, data, pos, np.array([0., 0., -1.]), None, True, -1, hit)
                        self.assertAlmostEqual(1.-dist, h+u*(k-h), places=6)
                        self.assertAlmostEqual(m.geom_size[hit[0], 1], world.width/2)

    def test_recovery_accelerates_and_sees_the_first_box(self):
        for name in COURSES:
            s = Session('fusion', world=course(name), balance=False)
            self.assertEqual(s.width, s.world.width)
            self.assertEqual(s.goal, s.world.goal)
            for i in range(150):
                s.command(dict(speed=2.2), i*.02)
                s.step(i*.02)
                if s.obstacle.last['detected']:
                    break
            self.assertTrue(s.obstacle.last['detected'])
            self.assertIsNone(s.terminal)
            self.assertGreater(s.p.d.qvel[0], 2.)
            self.assertLess(s.p.d.qpos[0], s.world.boxes[0]['x']-2.)
