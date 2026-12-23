"""Causal terrain observations, variable tread dimensions and separate support signals."""
import unittest
from pathlib import Path
import tempfile

import numpy as np

from .robust_env import geometry, run_episode
from .robust_audit import get_case
from .timing import TimingDriver
from .transfer_policy import BASELINE, SIZE, geometry_features, save
from .transfer_train import exchange, HandoverAudit, parameters, rollout, spec
from .transfer_trace import TransferAudit, stats


class TransferPolicyTests(unittest.TestCase):
    def test_gap_sign_and_absent_treads(self):
        # Inputs follow task_a.tools.d1g2_taska_timing.features.
        x = np.array([0.,1.,1.,1.,.5,.4])
        np.testing.assert_array_equal(geometry_features(x),0.)
        x[2:4] = 0.
        np.testing.assert_array_equal(geometry_features(x),0.)
        x[2:4] = (1.-.015/.30,1.+.015/.30)
        np.testing.assert_allclose(geometry_features(x),[1.,-1.,0.,.5,.4],atol=1.e-12)
        x[2:4] = (1.-.001/.30,1.+.001/.30)
        np.testing.assert_array_equal(geometry_features(x),0.)
        x[1] += .8
        self.assertAlmostEqual(geometry_features(x)[2],1.)

    def test_matched_spacing(self):
        for seed in (321,522,904):
            z,x = geometry('depth',seed)
            self.assertEqual(z,(.05,)*4)
            self.assertEqual(x,geometry('combined',seed)[1])
            self.assertEqual(x,geometry('terrain',seed)[1])

    def test_measurements_and_partial_exposure(self):
        m = get_case('terrain',6082)
        args = BASELINE,m['seed'],m['speed'],m['start']
        kw = dict(scenario='terrain',noise_seed=m['noise_seed'])
        row,steps,_ = run_episode(*args,**kw,audit_type=HandoverAudit)
        ref,s,_ = run_episode(*args,**kw,audit_type=TransferAudit)
        detail = stats(ref,s,ref['trace'])
        self.assertFalse(row['active_pass'])
        gap,front,rear = exchange(row['tread'],steps[1])
        self.assertEqual(gap,166)
        self.assertAlmostEqual(front,detail['front_tread180_ns'])
        self.assertAlmostEqual(rear,detail['rear_tread180_ns'])
        self.assertEqual(exchange(row['tread'],{'rear_flex_ms':None}),(None,None,None))
        missed = rollout((BASELINE,'baseline',None,0,spec(m,'original')))
        self.assertIsNone(missed['rear2_ms'])
        self.assertGreater(missed['rear2_observed_ms'],0.)
        self.assertTrue(np.isfinite(missed['reward']))

    def test_zero_weights_exact_and_independent_parameters(self):
        m = get_case('terrain',6082)
        args = (m['seed'],m['speed'],m['start'])
        kw = dict(scenario='terrain',noise_seed=m['noise_seed'])
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'zero.npz'
            save(p,np.zeros(SIZE))
            driver = TimingDriver(42,p,d435=True)
            self.assertFalse(hasattr(TimingDriver(42,BASELINE,d435=True).lift.prior.base.prior,'adapt'))
            a,b = parameters()
            driver.lift.set_weight(a)
            state = driver.lift.prior.prior.frozen.copy()
            driver.lift.set_weight(a+b)
            driver.lift.set_weight(a)
            np.testing.assert_array_equal(state,driver.lift.prior.prior.frozen)
            with self.assertRaises(ValueError):
                driver.lift.set_weight(np.full(SIZE,np.nan))
            first,old,_ = run_episode(BASELINE,*args,**kw)
            second,new,_ = run_episode(p,*args,**kw)
            self.assertEqual(old,new)
            self.assertEqual(first['xs'],second['xs'])


if __name__=='__main__':
    unittest.main()
