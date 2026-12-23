"""Check physical measurement conventions, historical reuse and selection independently."""
from collections import defaultdict
import math
import unittest

import numpy as np

from . import smooth_audit as a


class TestSmoothAudit(unittest.TestCase):
    def test_suite_is_disjoint_and_stratified(self):
        historical = list(a.cases(True))
        test = list(a.cases())
        self.assertEqual(len(historical),1262)
        self.assertEqual(len(test),360)
        self.assertEqual(set(dict(test)),set(range(4174,4534)))
        self.assertEqual(test,list(a.cases()))
        self.assertFalse({s[1:] for _,s in historical} & {s[1:] for _,s in test})
        groups = defaultdict(list)
        for _,(band,speed,offset,seed,start) in test:
            self.assertEqual(offset,0.)
            groups[band,seed].append((speed,2.-start))
        for band,lo,hi in a.BANDS:
            for seed in (41,42,43):
                v,d = np.array(groups[band,seed]).T
                for values,l,h in ((v,lo,hi),(d,1.65,2.35)):
                    bins = np.floor(40*(values-l)/(h-l))
                    np.testing.assert_array_equal(np.sort(bins),np.arange(40))

    def test_time_weighted_std_separates_bias(self):
        v = np.array([.1,.5,-.25,.81,.76])
        dt = np.array([.4,2.,2.,2.,1.2])
        avg = np.average(v,weights=dt)
        for cmd in (.45,.8):
            row = dict(speed=cmd,traverse_mps=avg,
                       traverse_rmse_mps=math.sqrt(np.average((v-cmd)**2,weights=dt)))
            self.assertAlmostEqual(a.speed_std(row)**2,np.average((v-avg)**2,weights=dt))
        self.assertIsNone(a.speed_std(dict(traverse_mps=None,traverse_rmse_mps=None)))

    def test_identical_runs_and_incomplete_crossings(self):
        i,spec = next(a.cases(True))
        pair,rows,risers = a.paired((i,spec,a.BASELINE,None))
        self.assertTrue(all(pair['delta_'+k]==0 for k in a.MEASURES))
        self.assertTrue(all(pair[k]==0 for k in a.JOINT))
        self.assertGreater(rows[0]['speed_std_mps'],0.)
        self.assertLess(rows[0]['speed_std_mps'],rows[0]['traverse_rmse_mps'])
        self.assertEqual(rows[0]['rear23_upward_impulse_ns'],
                         sum(s['rear_upward_impulse_ns'] for s in risers[1:3]))
        self.assertEqual(rows[0]['rear23_min_edge_mm'],min(s['rear_edge_mm'] for s in risers[1:3]))
        row = rows[1]
        row.update(traverse_mps=None,traverse_rmse_mps=None,traverse_min_mps=None,
                   traverse_max_mps=None,active_pass=0)
        risers[6]['rear_edge_mm'] = None
        a.annotate(row,risers[4:])
        for key in ('speed_std_mps','speed_span_mps','rear23_min_edge_mm','min_edge_mm',
                    'rear23_upward_impulse_ns','rear23_impulse_ns','rear23_precontact_ms',
                    'rear3_command_air_ms'):
            self.assertIsNone(row[key])
        partial = dict(pair)
        for k in (*a.MEASURES,*a.FLAGS,*a.split.MEASURES,*a.split.FLAGS,
                  *a.pace.MEASURES,*a.pace.FLAGS):
            partial['after_'+k] = row[k]
        a.differences(partial)
        s = a.summarize([pair,partial])
        self.assertTrue(all(s[k]==0 for k in a.JOINT))
        self.assertEqual(s['delta']['speed_std_mps']['missing'],1)
        self.assertEqual(s['after']['rear23_upward_impulse_ns']['valid'],1)

    def test_archive_equals_rerun(self):
        suite = list(a.cases(True))
        records,sources = a.historical(suite)
        self.assertEqual(len(records),1262)
        self.assertEqual(sum(len(s['checked']) for s in sources),18)
        self.assertEqual(set(dict(suite)),set(records))
        for i,spec in (suite[31],suite[-1]):
            self.assertEqual(a.measure(a.BASELINE,a.metadata(i,spec),'before'),records[i])

    def test_joint_success_requires_speed_and_each_riser(self):
        i,spec = next(a.cases(True))
        p,_,_ = a.paired((i,spec,a.BASELINE,None))
        for k in ('rear2_upward_impulse_ns','rear3_upward_impulse_ns','max_pitch_deg','speed_std_mps'):
            p['before_'+k] = 1.
            p['after_'+k] = .8
        for n in (2,3):
            p[f'after_rear{n}_edge_mm'] += .1
        a.differences(p)
        self.assertTrue(all(p[k] for k in a.JOINT))
        p['after_rear2_upward_impulse_ns'] = 1.1
        a.differences(p)
        self.assertFalse(p['active_within_lower_rear23_upward'])
        self.assertFalse(p['active_within_rear23_both_improved'])
        p['after_active_traverse_within_10pct'] = 0
        a.differences(p)
        self.assertFalse(any(p[k] for k in a.JOINT))

    def test_select_near_median_not_largest_improvement(self):
        rows = [dict(case=i,split='low',seed=43,start=.1,speed=.45,both_active=int(i!=1),
                     before_max_pitch_deg=15.,after_max_pitch_deg=v,
                     before_speed_std_mps=.2,after_speed_std_mps=.14)
                for i,v in enumerate((3.,12.,12.,12.,19.))]
        self.assertEqual(a.representative(rows,'low'),dict(case=2,seed=43,speed=.45,x=.1))
        self.assertIsNone(a.representative(rows,'fast'))


if __name__=='__main__':
    unittest.main()
