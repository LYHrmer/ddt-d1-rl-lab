"""Run with .venv_mac/bin/python -m unittest d1_mac.test_env."""
import unittest

import numpy as np

from .env import BRAKE, D1Flat, HORIZON, START


class FlatTests(unittest.TestCase):
    def setUp(self):
        self.env = D1Flat()

    def test_reproducible_reset_and_timing(self):
        e = self.env
        o1, _ = e.reset(seed=9)
        target = e.speed
        self.assertEqual((e.model.nq, e.model.nv, e.model.nu), (23, 22, 16))
        for tick in range(HORIZON):
            obs, _, term, trunc, info = e.step([0.])
            self.assertTrue(e.observation_space.contains(obs))
            self.assertFalse(term)
            self.assertEqual(trunc, tick + 1 == HORIZON)
            self.assertEqual(info["target"], target if START <= tick < BRAKE else 0.)
        self.assertAlmostEqual(e.data.time, 4.)
        np.testing.assert_array_equal(e.reset(seed=9)[0], o1)
        self.assertEqual(e.speed, target)

    def test_delay_clipping_and_direction(self):
        e = self.env
        e.reset(seed=0)
        e.step([0.])
        expected = e.data.qpos.copy()
        e.reset(seed=0)
        e.step([10.])
        np.testing.assert_array_equal(expected, e.data.qpos)
        np.testing.assert_array_equal(e.io.last_clipped, np.tile([0., 0., 0., 1.], 4))
        e.step([0.5])
        self.assertLessEqual(np.max(np.abs(e.data.ctrl[3::4])), 4.)
        for _ in range(90):
            _, _, term, _, info = e.step([.5])
            self.assertFalse(term)
        self.assertGreater(info["vx"], .5)

    def test_failure_and_nonfinite_actions(self):
        e = self.env
        e.reset(seed=2)
        with self.assertRaises(ValueError):
            e.step([np.nan])
        e.data.qpos[2] = .2
        self.assertTrue(e.step([0.])[2])


if __name__ == "__main__":
    unittest.main()
