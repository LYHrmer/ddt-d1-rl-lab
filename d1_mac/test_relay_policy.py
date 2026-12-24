"""Check that feedback changes drive allocation only when the residual is active."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .drive_server import Session, world_for
from .relay_audit import run
from .relay_policy import HIGH, INIT, Relay, load, save
from .traction_policy import Traction


class RelayPolicyTests(unittest.TestCase):
    def test_limits_and_serialization(self):
        with TemporaryDirectory() as root:
            p = Path(root)/'policy.json'
            save(p, INIT)
            np.testing.assert_array_equal(load(p), INIT)
            for bad in (INIT[:-1], HIGH+1, np.full_like(INIT, np.nan)):
                with self.assertRaises(ValueError):
                    save(p, bad)
            p.write_text(p.read_text().replace('relay-v1', 'unknown'))
            load.cache_clear()
            with self.assertRaises(ValueError):
                load(p)

    def test_drive_allocation(self):
        for feedback, front, obstacle, sign in [(True, True, True, 1), (True, False, True, -1),
                                                 (False, True, True, 0), (True, True, False, 0)]:
            actor = Relay(feedback=feedback)
            if obstacle:
                actor.map.z[0][7] = .06
            actor.force = [210., 180., 20., 20.] if front else [20., 20., 210., 180.]
            actor.hubs = [0.]*4
            _, wheels, _ = actor.step(None, np.eye(3), np.zeros(3), .6, .6, np.zeros(6), np.zeros(2))
            diff = actor.assist[0] - actor.assist[1]
            self.assertEqual(np.sign(diff), sign)
            self.assertAlmostEqual(wheels[2]-wheels[5], diff)
            self.assertEqual(any(actor.assist), obstacle)

    def test_layout_and_reset(self):
        for key, name, seed in [('quad_43202', 'quad_cross', 43202), ('quad_43202_slow', 'quad_split', 43202),
                                ('quad_44111', 'quad_split', 44111)]:
            s = Session(key)
            self.assertIs(s.world, world_for(name, seed))
            self.assertIsInstance(s.quad, Relay)
            s.quad.assist = [.3, -.6]
            s.quad.pitch_fold = s.quad.load = .1
            s.command(dict(speed=0.), 0.)
            s.step(0.)
            self.assertEqual(s.quad.assist, [0., 0.])
            self.assertEqual(s.quad.pitch_fold, 0.)
            self.assertEqual(s.quad.load, 0.)
        self.assertIs(type(Session('quad_cross', relay=False).quad), Traction)
        self.assertFalse(Session('flat').relay)

    def test_switch_validation(self):
        for switches in [((2., .5), (1., .68)), ((float('inf'), .5),), ((1., .9),)]:
            with self.assertRaises(ValueError):
                run('quad_split', switches=switches)
