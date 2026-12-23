"""Tests for D1 axle-load aggregation, cohort separation and replay selection."""
from collections import Counter, defaultdict
import unittest

import numpy as np

from . import balance_audit as a


class TestBalanceAudit(unittest.TestCase):
    def test_stratified_conditions_and_disjoint_ids(self):
        old = dict(a.cases(True))
        fresh = dict(a.cases())
        self.assertEqual(list(fresh), list(range(5014, 5494)))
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

    def test_gap_and_peaks_are_per_episode(self):
        samples = []
        for front, rear in (([1., 3., 0., 0.], [0., 1., 0., 0.]),
                            ([0., 1., 0., 0.], [0., 1., 1., 2.])):
            row = {a.FRONT:sum(front), a.REAR:sum(rear)}
            for axle, values in (('front', front), ('rear', rear)):
                row.update({f'{axle}{i}_upward_impulse_ns':v for i, v in enumerate(values, 1)})
            samples.append(a.support(row))
        self.assertEqual([s['axle_gap_ns'] for s in samples], [3., 3.])
        self.assertEqual([s['axle_peak_ns'] for s in samples], [4., 4.])
        self.assertEqual([s['riser_peak_ns'] for s in samples], [3., 2.])
        self.assertEqual(a.support({a.FRONT:None, a.REAR:0.}), dict.fromkeys(a.MEASURES))

    def test_improvements_require_success_in_both_arms(self):
        good = dict(both_active_within=1, **{'delta_'+k:-1. for k in a.LOWER})
        tie = good | dict(delta_speed_span_mps=0., delta_axle_gap_ns=None)
        counts = a.improved([good, tie, good | dict(both_active_within=0)])
        self.assertEqual(counts['total_and_gap'], 1)
        self.assertEqual(counts['speed_both'], 1)
        self.assertEqual(counts['both_axles'], 2)
        self.assertEqual(counts[a.PITCH], 2)

    def test_replay_uses_both_medians_without_focus_or_failed_pairs(self):
        for band, keys in a.REPLAY.items():
            rows = []
            for i, v in enumerate([10., 0., 10., 10., 15.]):
                row = dict(case=i, seed=41, speed=.5 if band=='low' else .65, start=.1,
                           split=band, both_active_within=int(i != 0))
                for k in keys:
                    row.update({'before_'+k:10., 'after_'+k:v})
                rows.append(row)
            rows[2]['before_'+keys[0]] = 11.
            self.assertEqual(a.representative(rows[::-1], band)['case'], 3)
            rows[2]['before_'+keys[0]] = 10.
            self.assertEqual(a.representative(rows[::-1], band)['case'], 2)
            for r in rows:
                r['split'] = 'focus'
            self.assertIsNone(a.representative(rows, band))

    def test_history_includes_3353_once_and_counts_old_focus_as_mid(self):
        suite = list(a.cases(True))
        archive, sources = a.historical(suite)
        self.assertEqual(len(suite), 2102)
        self.assertEqual(len(archive), 2102)
        self.assertEqual([len(s['checked']) for s in sources], [12, 9])
        self.assertIn(a.PROBE, sources[1]['checked'])
        self.assertEqual([i for i, (_, _, m) in archive.items() if m], [a.PROBE])
        counts = Counter(r['split'] for r, _, _ in archive.values())
        self.assertEqual(counts, dict(low=476, mid=724, fast=902))
        self.assertEqual(archive[4954][0]['split'], 'mid')
        self.assertAlmostEqual(archive[a.PROBE][2]['rear2_dx180_mm'], 90.42241381)
        spec = dict(suite)[a.PROBE]
        pair, rows, _, motion = a.paired((a.PROBE, spec, a.BASELINE, None))
        self.assertEqual(pair['both_active_within'], 1)
        self.assertEqual(len(motion), 2)
        self.assertEqual(rows[0]['traverse_mps'], archive[a.PROBE][0]['traverse_mps'])
        for k in a.LOWER:
            self.assertAlmostEqual(pair['delta_'+k], 0.)


if __name__ == '__main__':
    unittest.main()
