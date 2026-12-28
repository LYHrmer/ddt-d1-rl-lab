"""Check the read-only traction probe and the stored CV64 branch intervention."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .conditional_actions import ARMS
from .conditional_replay import (Session, historical, intervention, meter, traction)


class ReplayTests(unittest.TestCase):
    def test_reaction_direction(self):
        # Contact normal +x, then normal +z with first tangent along x.
        def contact(a, b, frame):
            return SimpleNamespace(geom=(a, b), frame=np.asarray(frame).ravel(), efc_address=0)

        z = [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]
        contacts = [contact(0, 1, z), contact(0, 2, np.eye(3)), contact(3, 0, z), contact(4, 1, z)]
        robot = SimpleNamespace(w=[1, 2, 3, 4], d=SimpleNamespace(contact=contacts),
                                m=SimpleNamespace(geom_bodyid=[0, 1, 2, 3, 4]))

        def wrench(_m, _d, _i, f):
            f[:] = [500., 20., 10., 0., 0., 0.]

        with patch('d1_mac.conditional_replay.mj.mj_contactForce', side_effect=wrench):
            # Normal impact and self contacts must not become driving force.
            np.testing.assert_array_equal(traction(robot), [20., -20.])

    def test_interval(self):
        sim = SimpleNamespace(sensors=SimpleNamespace(record=lambda p, u: None))
        flush = meter(sim)
        with patch('d1_mac.conditional_replay.traction', side_effect=lambda p: np.array([p, -p])):
            for i in range(10):
                sim.sensors.record(i, None)
            self.assertEqual(flush(False), {'frontTraction': 4.5, 'rearTraction': -4.5})
            with self.assertRaises(ValueError):
                flush(False)

    def test_cv64(self):
        from .grip_conditional import Conditional
        case = historical()
        self.assertTrue(case['balanced']['passed'])
        count = len(Session('stairs_80').snapshot()['poses'])
        record = intervention(case, Conditional, count)
        self.assertEqual(len(record['tracks']), len(ARMS))
        self.assertEqual(record['selection'][0], ARMS.index((0, 1)))
        self.assertIn(record['selection'][1], record['byPose'])
        self.assertEqual([ARMS[i][0] for i in record['byPose']], [0, 1])
        for arm, track in zip(ARMS, record['tracks'], strict=True):
            expected = arm not in {(1, 1), (1, 3)}
            self.assertEqual(track['success'], expected)
            self.assertAlmostEqual(track['seconds'], .4 if expected else .38)
            first = track['frames'][1]
            self.assertTrue(first['chosen'])
            self.assertEqual((first['pose'], first['mode']), arm)
            self.assertTrue(all(np.isfinite(f['frontTraction'] + f['rearTraction']) for f in track['frames']))
