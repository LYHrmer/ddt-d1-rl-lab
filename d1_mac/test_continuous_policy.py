"""Continuous actor, physical course provenance and fork equivalence."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import continuous_policy as policy, continuous_train as train
from . import continuous_rollout as fast
from .confidence_train import TargetAudit, measure
from .mixed_scene import course
from .robust_audit import measure as evaluate
from .robust_env import run_episode


class ContinuousPolicyTests(unittest.TestCase):
    def test_speed_features_are_smooth_across_old_cutoffs(self):
        rng = np.random.default_rng(962)
        head = policy.Continuous(rng.normal(size=policy.SIZE))
        obs = np.zeros(6)
        head.speed = .57
        for v in (.45,.50,.51,.54,.55,.68,.75,.80):
            self.assertAlmostEqual(policy.basis(v).sum(),1.)
            self.assertTrue(np.all(policy.basis(v)>0))
            a,b = [head.exchange(v+offset,obs,.73) for offset in (-1.e-7,1.e-7)]
            np.testing.assert_allclose(a,b,atol=1.e-5)
            self.assertGreater(np.linalg.norm(a),0.)
        self.assertFalse(np.allclose(head.exchange(.68,obs,.8),head.exchange(.49,obs,.8)))

    def test_original_approach_and_planned_layout(self):
        for meta in train.anchors():
            run = fast.setup(train.approach(meta),TargetAudit)
            self.assertAlmostEqual(run.sensor.audit.stairs[1].x,2.+meta['tread1_mm']/1000.)
            self.assertNotEqual(run.sensor.audit.stairs[1].x,2.3)
        h = (.05,.06,.07,.06)
        gaps = (.285,.315,.295)
        m = course('mixed',stair_geometry=(h,gaps),d435=True)
        self.assertAlmostEqual(m.edges[0][0],6.30)
        self.assertAlmostEqual(m.edges[-1][0],6.30+sum(gaps))
        self.assertAlmostEqual(m.edges[-1][1],sum(h))
        m0 = course('mixed')
        self.assertEqual(m0.edges,[(6.30,.04)])

    def test_frozen_prior_and_save(self):
        self.assertIsNone(policy.velocity(policy.BASELINE))
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'weights.npz'
            policy.save(p,train.initial())
            np.testing.assert_array_equal(policy.velocity(p),train.initial())
            with np.load(p,allow_pickle=False) as f:
                data = dict(f)
            data['confidence'][1] += .2
            np.savez(p,**data)
            with self.assertRaises(ValueError):
                policy.velocity(p)
            for w in (np.zeros(10),np.full(policy.SIZE,np.nan)):
                with self.assertRaises(ValueError):
                    policy.save(p,w)

    def test_optimized_rollouts_match_full_physics_on_both_anchors(self):
        w = train.initial()
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'candidate.npz'
            policy.save(p,w)
            for m in train.anchors()[:2]:
                rows,n = fast.train_group((train.approach(m),[w*.55,w]))
                self.assertGreater(n,0)
                row,steps,_ = run_episode(p,m['seed'],m['speed'],m['start'],audit_type=TargetAudit,
                              scenario=m['scenario'],noise_seed=m['noise_seed'],sensor_seed=m['sensor_seed'])
                self.assertEqual(rows[1],measure(row,steps,m['speed']))
                pair,_ = fast.evaluate_group((m,('before','after'),[None,w]))
                self.assertEqual(pair[0],evaluate((policy.BASELINE,'before',m)))
                self.assertEqual(pair[1],evaluate((p,'after',m)))

    def test_training_includes_rough_approaches_and_all_speed_bands(self):
        rng = np.random.default_rng(train.SEED)
        rows = [r for i in range(16) for r in train.batch(rng,i)]
        self.assertEqual(sum(r['mixed'] for r in rows),32)
        self.assertEqual(len(rows),256)
        for group in ('range','mixed','high'):
            speeds = [r['speed'] for r in rows if r['group']==group]
            self.assertTrue(min(speeds)<.5<.75<max(speeds))
        self.assertTrue(any(m['layout'] and max(m['layout'][0])>=.08 for m in rows))


if __name__=='__main__':
    unittest.main()
