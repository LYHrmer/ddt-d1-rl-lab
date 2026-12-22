"""Regression checks for the four-profile Mac training environment."""
import unittest

import numpy as np

from .basic import BasicEnv, KINDS, Preview, START, STOP, END


def options():
    return dict(speed=.6,x=.0,layout=100,grade=4.)


class BasicTests(unittest.TestCase):
    def test_geometry_uses_optical_depth(self):
        preview = Preview()
        self.assertIsNone(preview.measure(np.full((120,9),np.nan),[0.,0.,-1.]))
        for angle in (0.,4.,-4.):
            # Independent synthetic plane. X and Z are relative to the optical centre.
            v = (np.arange(3,480,4)-239.5)/732.999267578125
            slope = np.tan(np.radians(angle))
            dx = np.cos(np.pi/6) - v*np.sin(np.pi/6)
            dz = -np.sin(np.pi/6) - v*np.cos(np.pi/6)
            depth = np.broadcast_to((.55/(dx*slope-dz))[:,None],(120,9))
            _, grade, rms = preview.measure(depth,[0.,0.,-1.])
            self.assertAlmostEqual(grade,slope,places=8)
            self.assertAlmostEqual(rms,0.,places=8)

    def test_delayed_map_and_terrain_sign(self):
        channels = {}
        for kind in KINDS:
            env = BasicEnv(kind)
            obs, _ = env.reset(options=options())
            self.assertEqual(obs.shape,(12,))
            np.testing.assert_array_equal(obs[8:],np.zeros(4))
            self.assertEqual(env.preview.history[0][0],2)
            for _ in range(104):
                obs,_,fail,_,_ = env.step([0.])
                self.assertFalse(fail)
            self.assertEqual(len(env.preview.history),21)
            channels[kind] = obs[8:]
        np.testing.assert_allclose(channels['flat'],0.,atol=1e-6)
        self.assertGreater(channels['up'][2],.6)
        self.assertLess(channels['down'][2],-.6)
        self.assertGreater(channels['rough'][3],.1)

    def test_fixed_timing_and_brake(self):
        pair = [BasicEnv('flat') for _ in range(2)]
        for env in pair:
            env.reset(options=options())
        for i in range(END):
            for j, env in enumerate(pair):
                self.assertEqual(env.cmd,.6 if START<=i<STOP else 0.)
                _,_,fail,end,_ = env.step([0. if env.cmd else (-1.)**j])
                self.assertFalse(fail)
                self.assertEqual(end, i==END-1)
        np.testing.assert_array_equal(pair[0].p.d.qpos,pair[1].p.d.qpos)
