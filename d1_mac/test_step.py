"""Regression checks for P0/P1. Run from the clone with the local D1 XML."""
import unittest
from pathlib import Path
import json
import numpy as np
from .env import D1Flat
from .step_env import Plant, scene, ZERO, EDGE, ROOT
from .step_lift import Controller


class StepTests(unittest.TestCase):
    def test_zero_residual_matches_flat(self):
        original = D1Flat()
        original.reset(seed=42)
        plant = Plant(scene(False))
        for x in np.r_[np.zeros(10),np.linspace(0.,.7,45),np.linspace(.7,0.,45)]:
            original.step([x])
            plant.advance(x,ZERO)
            np.testing.assert_array_equal(plant.d.qpos, original.data.qpos)
            np.testing.assert_array_equal(plant.d.ctrl, original.data.ctrl)

    def test_velocity_excludes_free_translation(self):
        p = Plant(scene())
        p.d.qvel[9::4] = 1.
        p.estimate()
        expected = p.v
        p.v = 0.
        p.d.qvel[:3] = [21.,-15.,-7.]
        p.estimate()
        self.assertAlmostEqual(p.v,expected)
        self.assertAlmostEqual(p.base_obs(.9)[2],.9-expected,places=6)
        self.assertGreater(expected,.08)

    def test_delayed_height_and_blackout(self):
        for raised, blackout in [(True,False), (False,False), (True,True)]:
            p = Plant(scene(raised))
            p.reset(1.15)
            c = Controller(p, lambda _: [0.], blackout)
            for t in range(24):
                c.observe(0.)
                if t < 7 or blackout or not raised:
                    self.assertIsNone(c.tracker.anchor)
                    np.testing.assert_array_equal(c.ref,ZERO)
                p.advance(0.,ZERO)
            if raised and not blackout:
                self.assertIsNotNone(c.tracker.first)
                self.assertAlmostEqual(c.tracker.distance,EDGE-p.d.qpos[0],delta=.01)
                self.assertAlmostEqual(c.tracker.height,.04,delta=.002)

    def test_single_fifo_and_clipping(self):
        a,b = Plant(scene()),Plant(scene())
        a.advance(.1,np.array([.1,-.32,2.,0.,0.,0.]))
        b.advance(.1,ZERO)
        np.testing.assert_array_equal(a.d.qpos,b.d.qpos)
        a.advance(.1,ZERO)
        b.advance(.1,ZERO)
        self.assertLess(a.d.qpos[9],b.d.qpos[9])
        self.assertLessEqual(max(abs(a.d.ctrl[3::4])),4.)
        self.assertLessEqual(max(abs(a.d.ctrl)),80.)

    def test_paired_replay_when_available(self):
        folder = ROOT/'mac_runs'/'lift4-s42'
        if not (folder/'trace.json').is_file():
            self.skipTest('No local paired replay')
        from .step_train import frozen
        from .step_eval import evaluate
        base, actor = frozen(folder/'p0.zip'), frozen(folder/'p1.zip')
        trace = json.loads((folder/'trace.json').read_text())
        p = Plant(scene())
        for mode in ['p1','no_legs','p0','blackout']:
            row,frames = evaluate(p,base,actor,mode,trace['x0'],trace['speed'],True)
            expected = trace['clips']['p0' if mode=='blackout' else mode]
            self.assertEqual(len(expected),len(frames))
            np.testing.assert_allclose([f['q'] for f in frames],[f['q'] for f in expected],atol=1.e-7)
            self.assertEqual(row['active_pass'],int(mode=='p1'))
            if mode=='p1':
                self.assertGreater(min(row['front_pre_mm'],row['rear_pre_mm']),40.)
                self.assertGreater(row['sustained_ms'],500)


if __name__ == '__main__':
    unittest.main()
