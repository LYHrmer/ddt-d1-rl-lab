"""Check paired route coverage, odometry gates and speed denominators."""
from collections import Counter
import unittest

from . import continuous_terrain as t


def example(route):
    return next(m for m in t.cases() if m['route']==route and m['approach']==6)


class TerrainTests(unittest.TestCase):
    def test_stratified_routes_share_approaches(self):
        specs = list(t.cases())
        self.assertEqual(specs, list(t.cases()))
        self.assertEqual(len({m['case'] for m in specs}), len(t.ROUTES)*6)
        reference = None
        for name in t.ROUTES:
            group = [m for m in specs if m['route']==name]
            self.assertEqual(Counter(m['split'] for m in group), {'low':2,'mid':2,'fast':2})
            self.assertEqual(len({m['start'] for m in group}), 6)
            self.assertEqual(Counter(m['seed'] for m in group), {41:2,42:2,43:2})
            approaches = [(m['start'],m['speed'],m['seed'],m['layout']) for m in group]
            if reference is None:
                reference = approaches
            self.assertEqual(approaches, reference)
            for m in group:
                lo, hi = next((lo,hi) for band,lo,hi in t.BANDS if band==m['split'])
                self.assertTrue(lo<=m['speed']<hi)
                self.assertTrue(-.35<=m['start']<.35)
        self.assertEqual({g for k,g,_,_ in t.ROUTES.values() if k=='plain'}, {-7,-4,0,4,7})
        self.assertEqual({h[0] for k,_,h,_ in t.ROUTES.values() if k=='stairs' and len(set(h))==1},
                         {55,60,70,80,100})
        self.assertEqual(t.ROUTES['uneven'][2:], ((50,60,70,60),(285,315,295)))
        self.assertEqual({(len(h),h[0]) for k,_,h,_ in t.ROUTES.values() if k=='mixed'},
                         {(1,40),(4,50),(4,60)})

    def test_flat_stationary_is_not_arrival(self):
        m = example('flat')
        rows, steps = t.run_pair((t.BASELINE,m))
        self.assertFalse(steps)
        before, after = rows
        self.assertEqual(before, dict(after,mode='before'))
        self.assertEqual(before['hit'], 1)
        self.assertIsNone(before['active_pass'])
        self.assertIsNone(before['wheels_crossed'])
        self.assertAlmostEqual(before['traverse_s']*before['traverse_mps'], 3.)
        r = t.score(m, dict(before,x_end=m['start'],traverse_s=None,traverse_mps=None), [])
        self.assertEqual((r['stopped'],r['reached'],r['park_pass'],r['within'],r['hit']), (1,0,0,0,0))
        self.assertEqual(r['failure'], 'short_of_goal')
        self.assertEqual(t.summarize([before,r])['traverse_mps_n'], 1)
        fast = dict(before,traverse_mps=1.15*m['speed'],traverse_s=3./(1.15*m['speed']))
        self.assertEqual(t.score(m,fast,[])['failure'], 'speed')

    def test_single_and_four_stair_metrics_are_comparable(self):
        for route, rise, n, drive in (('mixed_40',40,1,8.5),('mixed_60',60,4,9.4)):
            m = example(route)
            rows, all_steps = t.run_pair((t.BASELINE,m))
            self.assertEqual(m['drive_m'], drive)
            self.assertEqual(len(all_steps), 2*n)
            self.assertEqual(rows[0], dict(rows[1],mode='before'))
            steps = all_steps[:n]
            for i, step in enumerate(steps):
                self.assertAlmostEqual(step['rise_mm'], rise)
                self.assertAlmostEqual(step['edge_m'], 6.30+.30*i)
                self.assertIn('rear_upward_impulse_ns', step)
            r = rows[0]
            self.assertEqual(r['hit'], r['active_pass']*r['within'])
            self.assertEqual(r['wheels_crossed'], all(s['crossed'] for s in steps))
            self.assertEqual(r['reached'], r['last_wheel_x_m']>steps[-1]['edge_m']+.30)
            self.assertEqual(r['failure'] is None, bool(r['hit']))
            if r['traverse_s'] is not None:
                self.assertAlmostEqual(r['traverse_mps']*r['traverse_s'], .50+.30*(n-1))
            else:
                self.assertEqual(r['within'], 0)
            stopped_short = dict(r,park_pass=1,active_pass=1,last_wheel_x_m=steps[-1]['edge_m']+.29)
            check = t.score(m,stopped_short,steps)
            self.assertFalse(check['park_pass'] or check['active_pass'] or check['hit'])


if __name__ == '__main__':
    unittest.main()
