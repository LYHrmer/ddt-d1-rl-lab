"""Independent action, camera ablation, geometry isolation and repeatability."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .drive_server import Session
from .quad_policy import Quad, Tracks, save, load, INIT, HIGH
from .quad_audit import run


class QuadTests(unittest.TestCase):
    def test_model_validation(self):
        with TemporaryDirectory() as root:
            p=Path(root)/'policy.json'
            save(p,INIT)
            np.testing.assert_array_equal(load(p),INIT)
            for bad in [INIT[:-1],HIGH+1,np.full_like(INIT,np.nan)]:
                with self.assertRaises(ValueError):
                    save(p,bad)

    def test_map_is_not_omniscient_and_expires(self):
        s=Session('quad_split')
        m=Tracks()
        rot=s.p.d.xmat[s.p.b].reshape(3,3)
        depth=s.sensors.depth(s.p)[0]
        m.update(depth,rot,0.)
        self.assertTrue(all(m.z))
        self.assertAlmostEqual(m.sample(0,1.9),0.)
        for _ in range(18):
            m.update(np.zeros_like(depth),rot,0.)
        self.assertFalse(any(m.z))

    def test_left_right_and_axles(self):
        for i,x in enumerate([.19,.19,-.18,-.18]):
            actor=Quad()
            side=i%2
            actor.map.z[side][round(x/.04)]=.048
            delta=np.zeros(6)
            legs,_,_=actor.step(None,np.eye(3),np.zeros(3),0.,.6,delta,np.zeros(2))
            self.assertLess(legs[i,2],0.)
            np.testing.assert_array_equal(np.delete(legs,i,axis=0),0.)
            np.testing.assert_array_equal(delta,0.)

    def test_joint_order_and_manual_override(self):
        s=Session('quad_rocks')
        p=s.p
        measured=p.base_obs(.6)
        p.d.qvel[22:]=88.
        np.testing.assert_array_equal(p.base_obs(.6),measured)
        p.d.qvel[22:]=0.
        s.command(dict(speed=.6),0.)
        s.step(0.)
        self.assertIsNotNone(s.quad.heading)
        s.command(dict(speed=.6,turn=.3),.02)
        s.step(.02)
        self.assertIsNone(s.quad.heading)
        self.assertEqual(len(s.snapshot()['rocks']),6)
        self.assertIsNone(Session('fusion').quad)
        self.assertIsNone(Session('flat').quad)

    def test_registered_pre_lifts_and_depth_ablation(self):
        a=run('quad_split')
        b=run('quad_split',blind=True)
        self.assertEqual(a['layout'],b['layout'])
        self.assertTrue(a['passed'])
        self.assertGreater(a['lifted'],b['lifted'])
        self.assertGreater(a['max_split_rad'],.1)
        self.assertTrue(all(v>.1 for v in a['peak_flex']))
