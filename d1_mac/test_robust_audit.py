"""Fixed test strata, variable travel distance and successful-pair denominators."""
from collections import Counter, defaultdict
import csv
import json
import unittest

import numpy as np

from . import robust_audit as a


class TestRobustAudit(unittest.TestCase):
    def test_separate_clean_grid_and_jitter(self):
        suite = list(a.cases())
        self.assertEqual(len(suite), 580)
        self.assertEqual(len({(r['suite'], r['case']) for r in suite}), 580)
        grid = list(a.cases('grid'))
        jitter = list(a.cases('jitter'))
        self.assertEqual(Counter(r['center'] for r in grid), {4706:25, 5453:25})
        self.assertEqual(Counter(r['center'] for r in jitter), {4706:25, 5453:25})
        with (a.ARCHIVE/'local.csv').open(newline='') as f:
            saved = [r for r in csv.DictReader(f) if r['mode']=='after']
        for r, old in zip(grid, saved, strict=True):
            self.assertEqual((r['grid_index'], r['center'], r['speed'], r['start'], r['seed']),
                             (int(old['index']), int(old['center']), float(old['speed']),
                              float(old['x']), int(old['seed'])))
        old = {(r['speed'], r['start']) for r in grid}
        for row in jitter:
            center = a.get_case('grid', row['center'])
            self.assertNotIn((row['speed'], row['start']), old)
            self.assertEqual(row['seed'], center['seed'])
            self.assertLessEqual(abs(row['speed']-center['speed']), .001)
            self.assertLessEqual(abs(row['start']-center['start']), .003)

    def test_shared_approaches_and_strata(self):
        groups = {s:list(a.cases(s)) for s in a.SCENARIOS}
        fields = ('case', 'split', 'seed', 'speed', 'start', 'noise_seed')
        keys = lambda rows: [tuple(r[k] for k in fields) for r in rows]
        clean = groups['clean']
        self.assertEqual([r['case'] for r in clean], list(range(6070,6166)))
        self.assertEqual(len({r['noise_seed'] for r in clean}), 96)
        for scenario, rows in groups.items():
            self.assertEqual(keys(clean), keys(rows))
            self.assertTrue(all(r['scenario']==scenario for r in rows))
        old = {(r['speed'], r['start'], r['seed']) for r in a.cases('previous')}
        strata = defaultdict(list)
        for r in clean:
            self.assertNotIn((r['speed'], r['start'], r['seed']), old)
            strata[r['split'],r['seed']].append((r['speed'], r['distance_m']))
        for b, lo, hi in a.BANDS:
            near, far = (1.86, 1.92) if b=='focus' else (1.65, 2.35)
            for seed in (41,42,43):
                speed, dist = np.array(strata[b,seed]).T
                for series, start, stop in ((speed,lo,hi), (dist,near,far)):
                    bins = np.floor(8*(series-start)/(stop-start))
                    np.testing.assert_array_equal(np.sort(bins), np.arange(8))
        for c, s, t, joint in zip(*groups.values(), strict=True):
            self.assertEqual(c['window_m'], 1.4)
            self.assertEqual(c['window_m'], s['window_m'])
            self.assertEqual(t['window_m'], joint['window_m'])
            self.assertAlmostEqual(t['window_m'], .5+sum(t[f'tread{i}_mm'] for i in range(1,4))/1000.)
            for j in range(1,5):
                self.assertEqual(t[f'rise{j}_mm'], joint[f'rise{j}_mm'])

    def test_paired_means_do_not_use_a_stall_as_a_low_impulse(self):
        meta = a.get_case('grid', 4706)
        ref = a.archives()
        row, steps, _ = a.measure((a.BASELINE, 'before', meta))
        a.check_archive(ref, row, steps)
        same = a.pair(meta, row, row | dict(mode='after'))
        self.assertEqual(same['both_active_within'], 1)
        with self.assertRaises(ValueError):
            a.pair(meta, row, row | dict(mode='after', noise_seed=33))
        # Case two improves from stuck to active. Case three remains too slow.
        recovered = same | dict(case=2, before_stalled=1, before_uncrossed_step=2,
                                 before_active_pass=0, before_active_traverse_within_10pct=0,
                                 both_active=0, both_active_within=0,
                                 before_rear_upward_impulse_ns=None, after_rear_upward_impulse_ns=42.)
        slow = same | dict(case=3, after_active_traverse_within_10pct=0,
                            both_active_within=0, after_rear_upward_impulse_ns=32.)
        stats = a.summarize([same, recovered, slow])
        self.assertEqual((stats['trials'],stats['shared_active'],stats['shared_hit']), (3,2,1))
        self.assertEqual(stats['before']['stall_by_step']['2'], 1)
        self.assertEqual(stats['before']['stall_ids'], [2])
        key = 'rear_upward_impulse_ns'
        self.assertEqual(stats['after'][key]['mean'], row[key])
        self.assertAlmostEqual(stats['active_only']['after'][key]['mean'], (row[key]+42.+32.)/3.)
        self.assertAlmostEqual(stats['common_active']['after'][key]['mean'], (row[key]+32.)/2.)
        empty = a.summarize([recovered])
        self.assertIsNone(empty['after'][key]['mean'])
        self.assertEqual(empty['active_only']['after'][key]['mean'], 42.)
        json.dumps(empty, allow_nan=False)

    def test_irregular_edges_use_physical_denominator(self):
        # Replay an archived command on an independent synthetic geometry.
        meta = a.get_case('grid', 5453)
        spec = a._case('terrain', 0, 'mid', meta['speed'], meta['seed'], meta['start'], 111)
        self.assertNotAlmostEqual(spec['window_m'], 1.4)
        row, steps, _ = a.measure((a.BASELINE, 'before', spec))
        self.assertAlmostEqual(spec['window_m'], steps[-1]['edge_m']-steps[0]['edge_m']+.50)
        if row['traverse_s'] is not None:
            self.assertAlmostEqual(row['traverse_mps']*row['traverse_s'], spec['window_m'])
        with self.assertRaises(ValueError):
            a.validate_geometry(spec | dict(tread1_mm=0.), steps)


if __name__ == '__main__':
    unittest.main()
