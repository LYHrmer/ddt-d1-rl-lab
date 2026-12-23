"""Check regression integrity and paired, unseen approaches around #6570."""
from collections import Counter
import math
import unittest
from unittest.mock import Mock, patch

from . import hard_audit as ev


class HardAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = ev.groups()
        cls.baseline = ev.ROOT/'fit/final.npz'

    def test_regressions_and_new_cases(self):
        g = self.groups
        self.assertEqual({k:len(v) for k,v in g.items()},
                         dict(common=480,prior=120,history=4,local=80,fresh=120,geometry=64,
                              confirm=120,confirm_local=64,confirm_geometry=64))
        self.assertEqual(len({ev.key(m) for group in g.values() for m in group}),1116)
        self.assertEqual(g['common']+g['history'],list(ev.ref.cases()))
        self.assertEqual(g['prior'],list(ev.efficient_audit.fresh()))
        self.assertEqual(g['fresh'],list(ev.fresh()))
        self.assertEqual(g['local'],list(ev.local()))
        old = {m['sensor_seed'] for name in ev.TABLE_SHA for m in g[name]}
        local = {m['sensor_seed'] for m in g['local']}
        fresh = {m['sensor_seed'] for m in g['fresh']}
        self.assertTrue(old.isdisjoint(local|fresh))
        self.assertTrue(local.isdisjoint(fresh))
        self.assertEqual((len(local),len(fresh)),(40,24))

    def test_second_holdout_uses_separate_draws(self):
        seen = set()
        for name,group in self.groups.items():
            seeds = {m['sensor_seed'] for m in group}
            if name.startswith('confirm'):
                self.assertTrue(seen.isdisjoint(seeds))
            seen.update(seeds)
        self.assertTrue(all(m['noise_seed'] in ev.FINAL_POOL for m in self.groups['confirm_geometry']))
        self.assertEqual(len({m['case'] for m in self.groups['confirm']}),24)

    def test_local_keeps_geometry_and_pairs_sensor_conditions(self):
        anchor = next(m for m in self.groups['common'] if ev.key(m)==('combined',6570))
        terrain,combined = self.groups['local'][:40],self.groups['local'][40:]
        for i,(a,b) in enumerate(zip(terrain,combined,strict=True),6676):
            self.assertEqual(ev.key(a),('terrain',i))
            self.assertEqual(dict(a,suite='combined',scenario='combined'),b)
            self.assertEqual((a['center'],a['seed']),(6570,42))
            for k in ('noise_seed','window_m',*(k for k in anchor if k.endswith('_mm'))):
                self.assertEqual(a[k],anchor[k])
        for k,width in [('speed',.008),('start',.020)]:
            bins = [int(20*(1+(m[k]-anchor[k])/width)) for m in combined]
            self.assertEqual(sorted(bins),list(range(40)))

    def test_nearest_real_layouts_without_outcome_filtering(self):
        anchor = next(m for m in self.groups['common'] if ev.key(m)==('combined',6570))

        def distance(seed):
            heights,gaps = ev.robust.geometry('terrain',seed)
            dh = [(1000*h-anchor[f'rise{i}_mm'])/4 for i,h in enumerate(heights,1)]
            dg = [(1000*g-anchor[f'tread{i}_mm'])/15 for i,g in enumerate(gaps,1)]
            return math.hypot(*dh,*dg)

        best = sorted(range(262036000,262056000),key=distance)[:32]
        terrain,combined = self.groups['geometry'][:32],self.groups['geometry'][32:]
        self.assertEqual([m['noise_seed'] for m in terrain],best)
        used = {m['sensor_seed'] for k,g in self.groups.items() if k!='geometry' for m in g}
        self.assertTrue(used.isdisjoint(best))
        for i,(a,b) in enumerate(zip(terrain,combined,strict=True),6740):
            self.assertEqual(ev.key(a),('terrain',i))
            self.assertEqual(dict(a,suite='combined',scenario='combined'),b)
            self.assertEqual(a['sensor_seed'],a['noise_seed'])
            self.assertAlmostEqual(a['geometry_l2'],distance(a['noise_seed']))
            self.assertEqual((a['center'],a['seed']),(6570,42))
            self.assertLess(abs(a['speed']-anchor['speed']),.008)
            self.assertLess(abs(a['start']-anchor['start']),.020)

    def test_fresh_stratification(self):
        fresh = self.groups['fresh']
        for name in ev.holdout.SCENARIOS:
            counts = Counter((m['split'],m['seed']) for m in fresh if m['suite']==name)
            self.assertEqual(counts,{(b,s):2 for b,*_ in ev.audit.BANDS for s in (41,42,43)})
        for i in range(6716,6740):
            cases = [m for m in fresh if m['case']==i]
            self.assertEqual([m['suite'] for m in cases],list(ev.holdout.SCENARIOS))
            for k in ('speed','start','seed','split','noise_seed','sensor_seed'):
                self.assertEqual(len({m[k] for m in cases}),1)

    def test_reference_pin_and_anchor(self):
        with patch.object(ev,'AUDIT_SHA','stale'):
            cache,info = ev.archives(self.groups,self.baseline)
            self.assertFalse(cache)
            self.assertIn('checksum',info['reason'])
        cache,info = ev.archives(self.groups,self.baseline)
        if not info['compatible']:
            self.skipTest(info['reason'])
        self.assertEqual(cache.keys(),{ev.key(m) for k in ev.TABLE_SHA for m in self.groups[k]})
        for suite in ('terrain','combined'):
            k = suite,6570
            self.assertIn(k,ev.CHECKS)
            row,steps,progress = cache[k]
            self.assertTrue(all(r['mode']=='before' for r in [row,*steps,progress]))
            self.assertEqual((row['stalled'],row['uncrossed_step']),(1,3))
        with patch.dict(ev.TABLE_SHA,history='stale'):
            cache,info = ev.archives(self.groups,self.baseline)
            self.assertFalse(cache)
            self.assertIn('checksum',info['reason'])

    def test_live_mismatch_discards_all_archived_rows(self):
        cache = {k:0 for k in ev.CHECKS}
        pool = Mock()
        pool.map.return_value = [([0],0)]*(len(cache)-1)+[([1],0)]
        with patch.object(ev,'archives',return_value=(cache,dict(compatible=True))):
            result,info = ev.verify(pool,self.groups,self.baseline,None,False)
        self.assertFalse(result)
        self.assertFalse(info['compatible'])
        self.assertEqual(info['checks'],16)
        self.assertIn('Live mismatch',info['reason'])
        with patch.object(ev,'archives',side_effect=AssertionError):
            result,info = ev.verify(None,self.groups,None,None,True)
            self.assertFalse(result)
            self.assertEqual(info['checks'],0)


if __name__=='__main__':
    unittest.main()
