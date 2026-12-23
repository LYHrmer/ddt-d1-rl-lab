"""Verify controller ranking and separation of frozen test samples."""
import unittest
import numpy as np

from .balance_audit import cases
from .balance_select import calibration, development, known, ranked, summarize
from .balance_train import initial


class BalanceSelectionTests(unittest.TestCase):
    def test_fresh_cases_disjoint(self):
        a,b = (set(development(more)) for more in (False,True))
        c = set(known())
        self.assertEqual((len(a),len(b),len(c)),(39,78,7))
        self.assertEqual(len(a|b|c),124)
        fresh = {(p,v,x) for _,(_,v,_,p,x) in cases()}
        self.assertFalse({(p,v,x) for _,p,v,x in a|b|c} & fresh)

    def test_identical_noncalibrated_rows(self):
        w = initial()
        variants = dict(calibration(w))
        self.assertEqual(len(variants),12)
        for r in variants.values():
            np.testing.assert_array_equal(w[1,[0,1,3,4]],r[1,[0,1,3,4]])
            self.assertLessEqual(abs(w[0,4,4]-r[0,4,4]),.064)
            self.assertTrue(np.all(r[:,2::3,3:]<w[:,2::3,3:]))

    def test_reject_slow_or_passive_then_balance(self):
        rows = [dict(band=b,stage='screen',hit=1,park=1,active=1,air=50,support=90,
                     bias=1.5,std=.147,span=.64,pitch=14.,front=42.,front1=41.,
                     rear=7.,up=49.,gap=35.,peak=42.)
                for b in ('low','mid','focus')]
        goal = summarize(rows)
        costly = summarize([rows[0]|dict(std=.16,rear=22.,up=64.,gap=20.)]+rows[1:])
        slow = summarize(rows+[rows[1]|dict(stage='retry',hit=0)])
        stalled = summarize(rows+[rows[1]|dict(stage='known',hit=0,active=0)])
        self.assertEqual(ranked(dict(goal=goal,costly=costly,slow=slow,stalled=stalled)),
                         ['goal','costly','slow','stalled'])


if __name__=='__main__':
    unittest.main()
