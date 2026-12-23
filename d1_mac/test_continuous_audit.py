"""Paired D1 evaluation must retain both failures and vary only designated inputs."""
from collections import Counter
import unittest
from unittest.mock import Mock, patch

from . import continuous_audit as ev


class ContinuousAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = ev.groups()
        cls.lookup = {ev.key(m):m for specs in cls.groups.values() for m in specs}
        cls.baseline = ev.ROOT.parent/'fit/final.npz'

    def test_complete_regression_and_unseen_strata(self):
        old = ev.hard.groups()
        self.assertEqual({k:self.groups[k] for k in ev.TABLE_SHA},old)
        self.assertEqual(sum(map(len,old.values())),1116)
        self.assertEqual(len(self.lookup),1388)
        fresh = self.groups['unseen']
        self.assertEqual(fresh,list(ev.hard.fresh(262206,6860)))
        self.assertEqual(len(fresh),120)
        for suite in ev.hard.holdout.SCENARIOS:
            counts = Counter((m['split'],m['seed']) for m in fresh if m['suite']==suite)
            self.assertEqual(counts,{(b,s):2 for b,*_ in ev.hard.audit.BANDS for s in (41,42,43)})
        used = {m[k] for group in old.values() for m in group for k in ('noise_seed','sensor_seed')}
        new = {m['sensor_seed'] for m in fresh+self.groups['resampled']}
        self.assertEqual(len(new),40)
        self.assertTrue(used.isdisjoint(new))
        self.assertTrue(all(262200000<=s<262300000 for s in new))

    def test_jitter_and_repeated_sensor_cases(self):
        for k in ev.ANCHORS:
            anchor = self.lookup[k]
            group = [m for m in self.groups['nearby'] if m['center']==k[1]]
            for m in group:
                for name in ('suite','scenario','seed','noise_seed','sensor_seed','window_m'):
                    self.assertEqual(m[name],anchor[name])
            for field,width in [('speed',.006),('start',.015)]:
                offsets = [(m[field]-anchor[field])/width for m in group]
                self.assertTrue(all(abs(x)<=1 for x in offsets))
                self.assertEqual(sorted(int(16*(1+x)) for x in offsets),list(range(32)))
                self.assertEqual(sorted(int(8*(1+x)) for x in offsets[:16]),list(range(16)))
        for j,m in enumerate(self.groups['resampled']):
            ref = self.lookup['combined',6916+j]
            self.assertEqual(m,dict(ref,case=6948+j,source_case=6916+j,sensor_seed=262226000+j))

    def test_sweep_fixed_approaches(self):
        self.assertEqual(len(self.groups['sweep']),72)
        for k in ev.ANCHORS:
            anchor = self.lookup[k]
            for j,speed in enumerate(range(45,81)):
                m = self.lookup[k[0],6964+j]
                self.assertEqual((m['center'],m['speed']),(k[1],speed/100))
                for name in ('start','seed','noise_seed','sensor_seed','distance_m','window_m',
                             *(n for n in anchor if n.endswith('_mm'))):
                    self.assertEqual(m[name],anchor[name])

    def test_pinned_archive_and_curve_preserve_stalls(self):
        with patch.object(ev,'AUDIT_SHA','stale'):
            cache,info = ev.archives(self.groups,self.baseline)
            self.assertFalse(cache)
            self.assertIn('checksum',info['reason'])
        cache,info = ev.archives(self.groups,self.baseline)
        if not info['compatible']:
            self.skipTest(info['reason'])
        self.assertEqual(cache.keys(),{ev.key(m) for k in ev.TABLE_SHA for m in self.groups[k]})
        self.assertEqual(len(set(ev.CHECKS)),24)
        for kind in ev.TABLE_SHA:
            self.assertTrue(any(ev.key(m) in ev.CHECKS for m in self.groups[kind]))
        for k,step in zip(ev.ANCHORS,(3,2),strict=True):
            self.assertIn(k,ev.CHECKS)
            row,steps,motion = cache[k]
            self.assertTrue(all(r['mode']=='before' for r in [row,*steps,motion]))
            self.assertEqual((row['stalled'],row['uncrossed_step']),(1,step))
            results = {k:((cache[k],cache[k]),0)}
            point, = ev.curve([self.lookup[k]],results)
            self.assertIsNone(point['before_traverse_mps'])
            self.assertEqual(point['after_uncrossed_step'],step)
            self.assertEqual(point['before_rear2_flex_rad'],steps[1]['rear_flex_rad'])
        with patch.dict(ev.TABLE_SHA,confirm_geometry='stale'):
            cache,info = ev.archives(self.groups,self.baseline)
            self.assertFalse(cache)
            self.assertIn('checksum',info['reason'])

    def test_drop_entire_archive_on_last_spot_mismatch(self):
        pool = Mock()
        pool.map.return_value = [([0],0)]*23+[([1],0)]
        cache = {k:0 for k in ev.CHECKS}
        with patch.object(ev,'archives',return_value=(cache,dict(compatible=True))):
            reused,info = ev.verify(pool,self.groups,self.baseline,None,False)
        self.assertFalse(reused)
        self.assertFalse(info['compatible'])
        self.assertEqual(info['checks'],24)
        self.assertIn('Live mismatch',info['reason'])
        with patch.object(ev,'archives',side_effect=AssertionError):
            reused,info = ev.verify(None,self.groups,None,None,True)
            self.assertFalse(reused)
            self.assertEqual(info['checks'],0)


if __name__=='__main__':
    unittest.main()
