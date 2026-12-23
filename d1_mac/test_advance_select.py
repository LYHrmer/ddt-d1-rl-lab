"""Keep condition strata, selection and the failed replay distinct."""
import unittest

import numpy as np

from .advance_audit import cases
from .advance_diagnose import fixed_speed, measure
from .advance_policy import BASELINE, initial
from .advance_select import calibration, development, ranked, summarize
from .smooth_diagnose import neighborhood


class AdvanceSelectionTests(unittest.TestCase):
    def test_unseen_cases_and_grid(self):
        def specs(extra):
            return {(p,v,x) for _,p,v,x in development(extra)}
        a,b = specs(False),specs(True)
        self.assertEqual((len(a),len(b)),(36,81))
        self.assertFalse(a & b)
        fresh = {(p,v,x) for _,(_,v,_,p,x) in cases()}
        local = {(p,v,x) for _,p,v,x in neighborhood()}
        fixed = {(p,v,x) for _,p,v,x in fixed_speed()}
        self.assertEqual(len(fixed),51)
        self.assertEqual({v for p,v,x in fixed},{.59})
        self.assertFalse(fixed & (a|b|fresh|local))
        self.assertFalse((a|b|local) & fresh)
        self.assertFalse((a|b) & local)

    def test_no_missing_data_reward_or_slow_policies(self):
        samples = [dict(band=band,stage='screen',hit=1,park=1,active=1,air=64,support=86,
                        pitch=14.,std=.14,bias=1.,up=60.,rear=18.,dx2=105.,speed=.59,
                        edge2=3.,up2=0.) for band in ('low','mid','focus')]
        fast = summarize(samples)
        lose = summarize(samples + [dict(samples[1],stage='known',active=0,hit=0,dx2=None)])
        slow = summarize(samples[:2] + [dict(samples[2],dx2=50.)])
        self.assertEqual(ranked(dict(lose=lose,slow=slow,fast=fast)),['fast','slow','lose'])
        self.assertEqual(lose['cost'],fast['cost'])

    def test_calibration_preserves_mid_leg_coefficients(self):
        w = initial()
        variants = dict(calibration(w))
        self.assertEqual(len(variants),11)
        for trial in variants.values():
            np.testing.assert_array_equal(trial[1,[0,1,3,4]],w[1,[0,1,3,4]])

    def test_archived_stall_force_and_progress(self):
        r = measure((BASELINE,'before',0,next(neighborhood())))
        self.assertAlmostEqual(r['front3_jx_ns'],-35.77991,places=4)
        self.assertAlmostEqual(r['rear2_accumulated_ns'],215.87027,places=4)
        self.assertIsNone(r['edge2'])
        self.assertIsNone(r['rear2_edge_ms'])
        self.assertAlmostEqual(r['dx2'],51.419816,places=5)


if __name__=='__main__':
    unittest.main()
