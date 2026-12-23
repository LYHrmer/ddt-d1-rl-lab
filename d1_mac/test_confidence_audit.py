"""Protect the fresh split, the sensor intervention and the previous failure identities."""
from collections import Counter
import unittest

from . import confidence_audit as a


class TestConfidenceAudit(unittest.TestCase):
    def test_approaches_are_matched_and_new(self):
        rows = list(a.cases())
        self.assertEqual(len(rows), 1014)
        self.assertEqual(len({(r['suite'],r['case']) for r in rows}), len(rows))
        clean = list(a.cases('clean'))
        self.assertEqual([r['case'] for r in clean], list(range(6410,6506)))
        self.assertEqual(len({r['noise_seed'] for r in clean}), 96)
        self.assertEqual(Counter((r['split'], r['seed']) for r in clean),
                         {(b,seed):8 for b,*_ in a.BANDS for seed in (41,42,43)})
        old = {(r['speed'],r['start']) for r in a.prior.cases()}
        for group in zip(*(a.cases(s) for s in a.SCENARIOS), strict=True):
            c,s,d,t,b = group
            self.assertNotIn((c['speed'],c['start']), old)
            for k in ('speed','start','seed','sensor_seed','noise_seed','case','split'):
                self.assertEqual(len({r[k] for r in group}), 1)
            for j in range(1,5):
                k = f'rise{j}_mm'
                self.assertEqual([r[k] for r in (c,s,d)], [50.]*3)
                self.assertEqual(t[k],b[k])
            for j in range(1,4):
                k = f'tread{j}_mm'
                self.assertEqual([r[k] for r in (c,s)], [300.]*2)
                self.assertEqual(d[k],t[k])
                self.assertEqual(t[k],b[k])

    def test_local_sensor_intervention(self):
        center = a.prior.get_case('combined', 6350)
        fixed, random = (list(a.cases(s)) for s in a.LOCAL)
        self.assertEqual(len(fixed), 50)
        self.assertEqual(len({(r['speed'],r['start']) for r in fixed}), 50)
        self.assertEqual(len({r['sensor_seed'] for r in random}), 50)
        for x,y in zip(fixed,random, strict=True):
            self.assertEqual(x['center'], 6350)
            self.assertEqual(x['scenario'], 'combined')
            self.assertEqual(x['sensor_seed'], center['sensor_seed'])
            self.assertNotEqual(y['sensor_seed'], x['sensor_seed'])
            self.assertEqual(dict(x,suite=y['suite'],sensor_seed=y['sensor_seed']), y)
            self.assertLessEqual(abs(x['speed']-center['speed']), .008)
            self.assertLessEqual(abs(x['start']-center['start']), .020)
            for k in center:
                if k.startswith(('rise','tread')) or k in ('window_m','seed','noise_seed'):
                    self.assertEqual(x[k], center[k])

    def test_archive_identity_and_failure_accounting(self):
        cache, info = a.archives()
        self.assertEqual(info['verified'], 434)
        checks = {(s,i) for s, ids in a.CHECKS.items() for i in ids}
        self.assertEqual(len(checks), 18)
        self.assertTrue(checks <= cache.keys())
        for suite, source in a.HISTORY.items():
            for m, previous in zip(a.cases(suite), a.prior.cases(source), strict=True):
                self.assertEqual(m, dict(previous, suite=suite))
                row = cache[suite,m['case']][0]
                if row['uncrossed_step']:
                    self.assertIn((suite,m['case']), checks)
        rows = []
        for i in (6350,6300):
            meta = a.get_case('prior_combined', i)
            row = cache['prior_combined',i][0]
            rows.append(a.robust.pair(meta,row,dict(row,mode='after')))
        stats = a.summarize(rows)
        self.assertEqual(stats['before']['stall_ids'], [6350])
        self.assertEqual(stats['before']['term'], 1)
        self.assertEqual(stats['before']['uncrossed_third_ids'], [6350,6300])
        self.assertEqual(stats['shared_hit'], 0)
        self.assertIsNone(stats['after']['rear3_edge_mm']['mean'])
        self.assertEqual(cache['old_combined',6083][0]['uncrossed_step'], 3)

    def test_reference_with_distinct_sensor_seed(self):
        cache, info = a.archives()
        meta = a.get_case('local_6082', 6383)
        self.assertNotEqual(meta['sensor_seed'],meta['noise_seed'])
        stored = cache['local_6082',6383]
        if (info['mujoco'],info['numpy']) == (a.mj.__version__,a.np.__version__):
            self.assertEqual(a.robust.measure((a.BASELINE,'before',meta)), stored)
        with self.assertRaisesRegex(ValueError,'Mismatched after approach'):
            a.robust.pair(meta,stored[0],dict(stored[0],mode='after',sensor_seed=meta['noise_seed']))


if __name__ == '__main__':
    unittest.main()
