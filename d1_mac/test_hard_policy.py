"""Test paired branches against independent physics, including camera disturbances."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import hard_policy as policy, hard_rollout as fast, hard_train as train
from .confidence_holdout import cases
from .confidence_train import TargetAudit,measure
from .robust_audit import measure as score
from .robust_env import run_episode

MODEL = Path(__file__).parent/'results/hard/fit/final.npz'


class HandoverTests(unittest.TestCase):
    def test_activation_from_depth_only(self):
        f = policy.exposure
        self.assertGreater(f(.53,.29,.053,.048),0.)
        self.assertEqual(f(.53,.30,.053,.048),0.)
        self.assertEqual(f(.53,.29,.050,.050),0.)
        self.assertEqual(f(.75,.29,.053,.048),0.)
        self.assertEqual(f(.53,.29,.053,.054),0.)

    def test_no_extrapolation_into_other_gaits(self):
        f = policy.exposure
        for speed in (.45,.50,.55,.61,.78):
            self.assertEqual(f(speed,.29,.053,.048),0.)
        self.assertGreater(f(.61,.29,.053,.048,policy.PILOT),0.)
        for speed in (.514,.525,.539):
            self.assertEqual(f(speed,.29,.053,.048),f(speed,.29,.053,.048,policy.PILOT))
        self.assertAlmostEqual(f(.545,.29,.053,.048),.5)
        self.assertAlmostEqual(f(.505,.29,.053,.048),.5)

    def test_only_handover_can_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'p.npz'
            expected = np.arange(policy.SIZE,dtype=float)
            policy.save(path,expected)
            np.testing.assert_array_equal(policy.velocity(path),expected)
            with np.load(path,allow_pickle=False) as src:
                data = dict(src)
            data['confidence'][0] += .01
            np.savez(path,**data)
            with self.assertRaisesRegex(ValueError,'Different base'):
                policy.velocity(path)
            for bad in (np.zeros(8),np.full(policy.SIZE,np.nan)):
                with self.assertRaises(ValueError):
                    policy.save(path,bad)

    def test_full_score_branch_and_inactive_path(self):
        w,v = map(policy.velocity,(policy.BASELINE,MODEL))
        for suite in ('combined','clean'):
            m = next(m for m in cases(suite) if m['case']==6570)
            scores,n = fast.evaluate_group((m,('before','after','before'),[w,v,w]))
            self.assertGreater(n,0)
            self.assertEqual(scores[0],scores[2])
            for i,(mode,path) in enumerate([('before',policy.BASELINE),('after',MODEL)]):
                self.assertEqual(scores[i],score((path,mode,m)))
            if suite=='combined':
                self.assertEqual(scores[0][0]['uncrossed_step'],3)
                self.assertTrue(scores[1][0]['active_traverse_within_5pct'])
            else:
                self.assertEqual(scores[0][0]['traverse_mps'],scores[1][0]['traverse_mps'])

    def test_training_snapshot_matches_new_camera_draw(self):
        m = train.nearby(np.random.default_rng(233),'combined')
        self.assertNotEqual(m['sensor_seed'],m['noise_seed'])
        w,v = map(policy.velocity,(policy.BASELINE,MODEL))
        rows,ticks = fast.train_group((m,[v,w]))
        self.assertGreater(ticks,0)
        for actual,path in zip(rows,(MODEL,policy.BASELINE)):
            row,steps,_ = run_episode(path,m['seed'],m['speed'],m['start'],audit_type=TargetAudit,
                             scenario=m['scenario'],noise_seed=m['noise_seed'],sensor_seed=m['sensor_seed'])
            self.assertEqual(actual,measure(row,steps,m['speed']))

    def test_neighbours_separate_from_selection(self):
        rng = np.random.default_rng(train.SEED)
        seeds = train.layouts(262060000,32)
        data = [m for i in range(16) for m in train.sample(rng,i,seeds)]
        self.assertEqual(len(data),128)
        self.assertEqual(sum(m['group']=='anchor' for m in data),16)
        self.assertEqual(sum(m['group']=='geometry' for m in data),32)
        self.assertTrue(set(seeds).isdisjoint(m['noise_seed'] for m in train.development()))
        self.assertTrue(all(262060000<=s<262070000 for s in seeds))


if __name__=='__main__':
    unittest.main()
