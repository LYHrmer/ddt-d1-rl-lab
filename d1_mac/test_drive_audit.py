"""Checks of the D1 drive evaluation independent of newly trained weights."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import drive_audit as a


class TestDriveAudit(unittest.TestCase):
    def test_new_conditions_stratified_and_disjoint(self):
        old = dict(a.cases(True))
        fresh = dict(a.cases())
        self.assertEqual(a.SEED, 261406)
        self.assertEqual(a.BANDS[-1], ('focus', .57, .61))
        self.assertEqual(list(fresh), list(range(5494, 5974)))
        self.assertEqual(fresh, dict(a.cases()))
        self.assertFalse(set(old) & set(fresh))
        conditions = {s[1:] for s in fresh.values()}
        self.assertEqual(len(conditions), 480)
        self.assertFalse(conditions & {s[1:] for s in old.values()})
        groups = defaultdict(list)
        for i, spec in fresh.items():
            band, v, offset, seed, start = spec
            self.assertEqual(offset, 0.)
            self.assertEqual(a.metadata(i, spec)['split'], band)
            groups[band, seed].append((v, 2.-start))
        for band, lo, hi in a.BANDS:
            for seed in (41, 42, 43):
                speeds, distances = np.array(groups[band, seed]).T
                for values, l, h in ((speeds, lo, hi), (distances, 1.65, 2.35)):
                    bins = np.floor(40*(values-l)/(h-l))
                    np.testing.assert_array_equal(np.sort(bins), np.arange(40))

    def test_speed_tolerance_inclusive_and_missing_speed(self):
        for ratio, passed in ((.9499, 0), (.95, 1), (1., 1), (1.05, 1), (1.0501, 0), (None, 0)):
            row = dict(traverse_ratio=ratio, bias_pct=None if ratio is None else (ratio-1)*100,
                       active_pass=1)
            stats = a.speed_metrics(row)
            self.assertEqual(stats['within_5pct'], passed)
            self.assertEqual(stats['active_traverse_within_5pct'], passed)
            if ratio is None:
                self.assertIsNone(stats['abs_bias_pct'])
            else:
                self.assertAlmostEqual(stats['abs_bias_pct'], abs(100*ratio-100))
            row['active_pass'] = 0
            self.assertEqual(a.speed_metrics(row)['active_traverse_within_5pct'], 0)

    def test_replay_separates_history_and_typical_new_low(self):
        rows = []
        for i, v in enumerate([10., 0., 10., 10., 15.]):
            row = dict(case=i, seed=41, speed=.5, start=.1, split='low', both_active_within=int(i != 0))
            for k in a.REPLAY:
                row.update({'before_'+k:10., 'after_'+k:v})
            rows.append(row)
        rows[2]['before_rear_upward_impulse_ns'] = 11.
        self.assertEqual(a.representative(rows[::-1], 'low')['case'], 3)
        rows[2]['before_rear_upward_impulse_ns'] = 10.
        self.assertEqual(a.representative(rows[::-1], 'low')['case'], 2)
        self.assertIsNone(a.representative([], 'low'))
        source = json.loads((a.ROOT/'slowdown.json').read_text())['mid']
        self.assertEqual(a.representative(rows, 'mid'), source)
        self.assertEqual(source['case'], 5180)
        self.assertNotIn(5180, dict(a.cases()))

    def test_cached_inputs_are_validated(self):
        suite = [(i, (label, (lo+hi)/2, 0., 42, .05)) for i, (label, lo, hi) in enumerate(a.BANDS)]
        rows = []
        for case in suite:
            r = dict(**a.metadata(*case), mode='before')
            rows.append((r, [dict(**r, step=n) for n in range(1, 5)], {}))
        config = a.fingerprint()
        with tempfile.TemporaryDirectory() as tmp, patch.object(a, '_before', lambda c:rows[c[0]]):
            path = Path(tmp)/'cache.json'
            path.write_text(json.dumps(dict(config=config, rows=rows)))
            self.assertEqual(list(a.cached(path, suite)[0].values()), rows)
            with self.assertRaises(ValueError):
                a.cached(path, suite[::-1])
            path.write_text(json.dumps(dict(config=config | dict(seed=-1), rows=rows)))
            with self.assertRaises(ValueError):
                a.cached(path, suite)

    def test_history_matches_frozen_baseline_including_both_probes(self):
        suite = list(a.cases(True))
        archive, sources = a.historical(suite)
        self.assertEqual(len(suite), 2582)
        self.assertEqual(len(archive), 2582)
        self.assertEqual([len(s['checked']) for s in sources], [12, 9])
        self.assertIn(5180, sources[0]['checked'])
        self.assertIn(3353, sources[1]['checked'])
        self.assertEqual({i for i, (_, _, m) in archive.items() if m}, {3353, 5180})
        counts = Counter(r['split'] for r, _, _ in archive.values())
        self.assertEqual(counts, dict(low=596, mid=964, fast=1022))
        self.assertEqual(archive[5414][0]['split'], 'mid')
        self.assertAlmostEqual(archive[5180][2]['rear2_dx180_mm'], 70.24901350)
        pair, rows, _, motion = a.paired((5180, dict(suite)[5180], a.balance.BASELINE, archive[5180]))
        self.assertEqual(pair['before_active_pass'], 1)
        self.assertEqual(pair['before_active_traverse_within_10pct'], 0)
        self.assertEqual(len(motion), 2)
        stats = a.summarize([pair])
        self.assertEqual(stats['active_traverse_within_5pct']['gained'], 1)
        self.assertAlmostEqual(stats['before']['abs_bias_pct']['mean'], 18.92769841)
        self.assertEqual(stats['improved']['abs_bias_pct'], 0)
        self.assertAlmostEqual(pair['delta_abs_bias_pct'], rows[1]['abs_bias_pct']-rows[0]['abs_bias_pct'])


if __name__ == '__main__':
    unittest.main()
