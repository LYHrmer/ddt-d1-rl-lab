"""Independent draws, identical-policy replay and the treatment of partial crossings."""
from collections import Counter
import csv
import unittest

from . import pace_audit as audit


class PaceAuditTests(unittest.TestCase):
    def test_suites(self):
        previous = {}
        for filename in ('pairs.csv', 'regression/pairs.csv'):
            with (audit.BASELINE.parent/filename).open() as f:
                for r in csv.DictReader(f):
                    i = int(r['case'])
                    if filename == 'pairs.csv' or i in audit.PROBES:
                        previous[i] = float(r['speed']), float(r['offset']), int(r['seed']), float(r['start'])
        self.assertEqual(len(previous), 602)
        self.assertEqual({i: spec[1:] for i, spec in audit.cases(True)}, previous)
        fresh = list(audit.cases())
        self.assertEqual(fresh, list(audit.cases()))
        self.assertEqual(len(fresh), 300)
        self.assertEqual(set(dict(fresh)), set(range(3394, 3694)))
        self.assertFalse(previous.keys() & dict(fresh).keys())
        self.assertTrue(set(previous.values()).isdisjoint(spec[1:] for i, spec in fresh))
        strata = Counter()
        for _, (label, speed, offset, seed, x) in fresh:
            self.assertTrue(.45 <= speed <= .80)
            self.assertEqual(label, 'fast' if speed >= .75 else 'standard')
            self.assertTrue(1.65 <= 2.+offset-x <= 2.35)
            strata[label, seed] += 1
        self.assertEqual(strata, {(k, seed): n for k, n in (('fast', 60), ('standard', 40))
                                  for seed in range(41, 44)})

    def test_demo_identical_and_partial(self):
        pair, rows, steps = audit.paired((1710, dict(audit.cases(True))[1710], audit.BASELINE))
        before, after = rows
        self.assertEqual(len(steps), 8)
        self.assertAlmostEqual(before['rear3_edge_mm'], 3.362, places=2)
        self.assertEqual(before['rear3_free'], 0)
        self.assertLess(before['rear3_margin_mm'], 0)
        self.assertGreater(before['rear3_impulse_ns'], 0)
        self.assertEqual(before['front3_free'], 1)
        self.assertEqual(before['front3_impulse_ns'], 0.)
        self.assertAlmostEqual(before['total_impulse_ns'],
                               sum(s[a+'_impulse_ns'] for s in steps[:4] for a in audit.AXLES))
        self.assertTrue(all(pair['delta_'+k] == 0 for k in audit.MEASURES))
        self.assertTrue(all(pair[k] == 0 for k in audit.JOINT))

        # An interrupted trajectory must never earn a zero-impulse success.
        steps[6]['rear_edge_mm'] = None
        steps[6]['rear_impulse_ns'] = 0.
        after.update(active_pass=0, stair_mps=None, traverse_mps=None)
        audit.annotate(after, steps[4:])
        self.assertIsNone(after['total_impulse_ns'])
        self.assertIsNone(after['rear3_impulse_ns'])
        partial = {**pair, **{'after_'+k: after[k] for k in (*audit.FLAGS, *audit.MEASURES)}}
        audit.differences(partial)
        stats = audit.summarize([pair, partial])
        self.assertEqual(stats['active_pass']['lost'], 1)
        self.assertEqual(stats['delta']['total_impulse_ns']['missing'], 1)
        self.assertEqual(stats['after']['speed_ratio']['valid'], 1)
        self.assertEqual(stats['before']['front3_impulse_ns']['zero'], 2)
        self.assertTrue(all(stats[k] == 0 for k in audit.JOINT))

    def test_separate_mean_speed_and_tracking(self):
        pair = {mode+'_'+k: 1 for mode in ('before', 'after') for k in audit.MEASURES}
        pair.update(after_active_pass=1, after_active_within_10pct=1, after_active_traverse_within_10pct=1,
                    after_stair_mps=1.1, after_abs_error_mps=1.1, after_total_impulse_ns=.95,
                    after_rear2_impulse_ns=.9, after_rear3_impulse_ns=.9,
                    after_traverse_mps=.99, after_traverse_rmse_mps=.8)
        audit.differences(pair)
        self.assertEqual(pair['active_no_slower_less_impulse'], 1)
        self.assertEqual(pair['active_closer_less_impulse'], 0)
        self.assertEqual(pair['active_traverse_no_slower_less_impulse'], 0)
        self.assertEqual(pair['active_lower_rmse_less_impulse'], 1)
        self.assertEqual(pair['rear_both_lower'], 1)


if __name__ == '__main__':
    unittest.main()
