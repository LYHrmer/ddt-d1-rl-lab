from copy import deepcopy
import unittest

from .split_audit import cases
from .split_select import BANDS, development, rank, summary


class SelectionTests(unittest.TestCase):
    def test_dev_disjoint_balanced(self):
        a,b = map(lambda extra:set(development(extra)),(False,True))
        self.assertEqual((len(a),len(b)),(72,162))
        self.assertFalse(a & b)
        test = {(p1,v,x) for regression in (False,True)
                for _, (_,v,offset,p1,x) in cases(regression)}
        self.assertFalse({(p1,v,x) for _,p1,v,x in a|b} & test)
        for band,(lo,hi) in BANDS.items():
            for p in (41,42,43):
                group = [v for k,p1,v,x in a|b if k==band and p1==p]
                self.assertEqual(len(group),26)
                self.assertTrue(all(lo<=v<=hi for v in group))

    def test_gates_precede_pareto_and_score(self):
        rows = [dict(band=b,active=1,park=1,hit=1,over=0,support=30,air=26,
                     rmse=.16,normal=120.,upward=90.,pitch=15.,bias=1.) for b in BANDS for _ in range(3)]
        winner = summary(rows)
        choices = {'full':winner}
        for key in ('active','park','hit','support'):
            altered = [r | {'rmse':.02,'normal':15.,'upward':10.} for r in rows]
            altered[0][key]=0
            choices[key] = summary(altered)
        choices['higher_force'] = summary([r | {'upward':140.} for r in rows])
        self.assertEqual(rank(choices)[0],'full')
        self.assertTrue(choices['higher_force']['dominated'])
        self.assertFalse(choices['full']['dominated'])

    def test_worst_band_matters(self):
        rows = [dict(band=b,active=1,park=1,hit=1,over=0,support=40,air=40,
                     rmse=.14,normal=140.,upward=120.,pitch=16.,bias=2.) for b in BANDS for _ in range(4)]
        misses = deepcopy(rows)
        for i in (0,1):
            rows[i]['hit'] = 0
        for i in (0,4):
            misses[i]['hit'] = 0
        self.assertEqual(rank(dict(one_band=summary(rows),balanced=summary(misses)))[0],'balanced')


if __name__=='__main__':
    unittest.main()
