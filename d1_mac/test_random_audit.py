"""Audit checks use a previously published regression, never holdout rollouts."""
import unittest

from .d435 import OLD
from .random_audit import METRICS, paired, summarize


class RandomAuditTests(unittest.TestCase):
    def test_previous_d435_is_baseline(self):
        pair, rows, steps = paired((1, ('published', .60, .19, 43, .083), OLD))
        self.assertEqual(pair['split'], 'regression')
        self.assertAlmostEqual(pair['distance_m'], 2.107)
        self.assertEqual([row['mode'] for row in rows], ['before', 'after'])
        self.assertEqual(len(steps), 8)
        self.assertEqual(rows[0]['missed_steps'], '3')
        self.assertTrue(pair['before_park_pass'])
        self.assertFalse(pair['before_active_pass'])
        self.assertFalse(pair['before_third_rear_active'])
        self.assertEqual(pair['before_rear3_pre_mm'], steps[2]['rear_pre_mm'])
        self.assertAlmostEqual(pair['before_rear3_pre_mm'], .295, places=2)

    def test_equal_totals_do_not_hide_regressions(self):
        pairs = []
        for before, after in ((0, 1), (1, 0), (1, 1), (0, 0)):
            pair = dict(before_steps_active=3+before, after_steps_active=3+after)
            for metric in METRICS:
                pair['before_'+metric] = before
                pair['after_'+metric] = after
            pairs.append(pair)
        stats = summarize(pairs)
        self.assertEqual(stats['trials'], 4)
        self.assertEqual(stats['before'], stats['after'])
        self.assertEqual(stats['active_pass'], dict(gained=1, lost=1))


if __name__ == '__main__':
    unittest.main()
