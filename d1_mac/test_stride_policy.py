"""Check the command history, handover, exact schedule and frozen baseline."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .drive_server import Session, world_for
from .relay_policy import Relay
from .stride_audit import run, speed_changes
from .stride_policy import Stride, INIT, LOW, HIGH, save, load


class StrideTests(unittest.TestCase):
    def test_serialization(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'params.json'
            save(path, INIT)
            np.testing.assert_array_equal(load(path), INIT)
            for value in (HIGH+.1, LOW-.1, INIT[:-1], np.full_like(INIT, np.nan)):
                with self.assertRaises(ValueError):
                    save(path, value)
            path.write_text(path.read_text().replace('stride-v1','stride-v0'))
            load.cache_clear()
            with self.assertRaises(ValueError):
                load(path)

    def simulated_step(self, a, target):
        a.force = [200., 190., 10., 30.]
        a.hubs = [0.]*4
        a.map.z[0][7] = .06
        return a.step(None, np.eye(3), np.zeros(3), .6, target, np.zeros(6), np.zeros(2))

    def test_command_changes(self):
        old, new = Relay(), Stride(INIT)
        for _ in range(3):
            for a, b in zip(self.simulated_step(old, .68), self.simulated_step(new, .68)):
                np.testing.assert_array_equal(a, b)
        self.assertEqual(new.change, 0.)
        _, wheels, _ = self.simulated_step(new, .52)
        _, reference, _ = self.simulated_step(old, .52)
        self.assertGreater((wheels-reference)[2], (wheels-reference)[5])
        self.assertGreater(new.braking, 0.)
        initial = new.change
        self.simulated_step(new, .52)
        self.assertLess(new.change, initial)
        self.simulated_step(new, .68)
        self.assertLess(new.braking, 0.)
        new.reset()
        self.assertIsNone(new.prev_cmd)
        self.assertEqual((new.change, new.braking, new.load), (0., 0., 0.))

    def test_driver(self):
        s = Session('quad_48131',tempo=False)
        self.assertIs(s.world, world_for('quad_split',48131))
        self.assertIsInstance(s.quad, Stride)
        self.assertIs(type(Session('quad_split', stride=False).quad), Relay)
        self.assertIs(Session('quad_48108').world, world_for('quad_cross',48108))
        self.assertFalse(Session('flat').stride)
        start = s.p.tick
        for i in range(1500):
            s.p.tick = start+i
            v = .68
            for t, speed in speed_changes(.68):
                if i>=round(50*t):
                    v = speed
            self.assertEqual(s._pace(.68, 0., 0.), v)
            self.assertEqual(s._pace(.68, .15, 0.), .68)
            self.assertEqual(s._pace(.68, 0., .4), .68)
            self.assertEqual(s._pace(.6, 0., 0.), .6)
            self.assertEqual(s._pace(0., 0., 0.), 0.)

    def test_session_matches_audit(self):
        s = Session('quad_48131',tempo=False)
        for i in range(1200):
            s.command(dict(speed=.68), i*.02)
            s.step(i*.02)
            if s.terminal:
                break
        r = run('quad_split', 48131, .68, switches=speed_changes(.68))
        self.assertTrue(r['stable'])
        self.assertEqual(s.terminal, r['terminal'])
        self.assertEqual((i+1)*.02, r['time_s'])
        self.assertAlmostEqual(s.p.d.qpos[0], r['x'], places=10)
