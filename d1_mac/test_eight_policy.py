"""Optical activation, archive compatibility and branched training on 8 cm stairs."""
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import eight_policy as policy, eight_train as train
from .curriculum_audit import _template,route_world
from .efficient_rollout import begin,finish


def rollout(m,path):
    world,audit = route_world(m)
    scenario = 'sensor' if 'sensor_seed' in m else 'clean'
    return begin(dict(m,scenario=scenario,noise_seed=m['layout']),audit,
                 template=partial(_template,path),world=world,drive_m=m['drive_m'])


class EightPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.path = Path(directory.name)/'policy.npz'
        cls.w = np.broadcast_to(.55*policy.BOUND,policy.SHAPE).copy()
        policy.save(cls.path,cls.w)
        cls.meta = train.sample(np.random.default_rng(37),.765,noise=False,variable=False)

    def test_archive_and_limits(self):
        with np.load(self.path,allow_pickle=False) as data:
            for k,v in train.parent().items():
                np.testing.assert_array_equal(data[k],v)
            self.assertEqual(str(data['eight_version']),policy.VERSION)
            np.testing.assert_array_equal(policy.AxleTransfer(data).eight,self.w)
            with self.assertRaisesRegex(ValueError,'Unsupported'):
                policy.AxleTransfer(dict(data,eight_version='unknown'))
        for broken in (self.w.T,2.*self.w,np.full(policy.SHAPE,np.nan)):
            with self.assertRaises(ValueError):
                policy.validate(broken)

    def test_interpolation_saturates_and_is_continuous(self):
        w = self.w*np.array([[-1.],[0.],[1.]])
        for i,k in enumerate(policy.KNOTS):
            np.testing.assert_allclose(policy.interpolate(w,k),w[i],atol=1.e-12)
            for side in (-1.,1.):
                np.testing.assert_allclose(policy.interpolate(w,k+side*1.e-9),w[i],atol=1.e-7)
        np.testing.assert_array_equal(policy.interpolate(w,0.),w[0])
        np.testing.assert_array_equal(policy.interpolate(w,1.),w[-1])

    def test_real_depth_required_on_same_stairs(self):
        run = rollout(self.meta,self.path)
        actor = run.driver.driver.lift.handover
        self.assertIsInstance(actor,policy.AxleTransfer)
        self.assertFalse(actor.cues)
        row,_ = finish(run)
        self.assertGreater(row['camera_frames'],0)
        self.assertEqual(len(actor.cues),4)
        self.assertTrue(all(0.<u<=1. for _,u in actor.cues))
        results = []
        for path in (self.path,policy.BASELINE):
            blind = rollout(self.meta,path)
            blind.sensor.depth = lambda p,save=False: (None,None)
            results.append(finish(blind))
            if path==self.path:
                self.assertFalse(blind.driver.driver.lift.handover.cues)
        self.assertEqual(results[0],results[1])

    def test_clean_lower_stairs_match_parent(self):
        for h in (50,60,70):
            with self.subTest(height_mm=h):
                m = dict(self.meta,route=f'stairs_{h}',heights_m=(h*.001,)*4)
                run = rollout(m,self.path)
                self.assertEqual(finish(run),finish(rollout(m,policy.BASELINE)))
                self.assertFalse(run.driver.driver.lift.handover.cues)

    def test_shared_prefix_matches_independent_file_rollouts(self):
        m = train.sample(np.random.default_rng(237),.768,noise=True,variable=True)
        variants = [self.w,-self.w,np.zeros_like(self.w)]
        shared = train.trial((m,variants))
        self.assertEqual(len(shared),len(variants))
        self.assertNotEqual(shared[0],shared[1])
        for i,w in enumerate(variants):
            path = self.path.with_name(f'branch-{i}.npz')
            policy.save(path,w)
            self.assertEqual(shared[i],train.measure(rollout(m,path),m))


if __name__=='__main__':
    unittest.main()
