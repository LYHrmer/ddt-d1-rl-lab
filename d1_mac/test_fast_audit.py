"""Validate the sampling plan and replay only publicly documented cases."""
from collections import Counter
import unittest

from .fast_audit import BASELINE, PROBE, archived, cases, history, paired, summarize


class FastAuditTests(unittest.TestCase):
    def test_strata_without_rollouts(self):
        # Only inspect inputs. No policy is evaluated on the held-out approaches.
        suite = list(cases())
        self.assertEqual(suite[:993], list(history(True)))
        self.assertEqual(len(suite), 1593)
        self.assertEqual(len(set((v, 2.+o-x) for _, v, o, _, x in suite)), 1593)
        for label, n, lo, hi in [('fast', 360, .75, .8), ('standard', 240, .45, .75)]:
            part = [case for case in suite[993:] if case[0] == label]
            self.assertEqual(Counter(c[3] for c in part), {seed: n//3 for seed in (41, 42, 43)})
            for _, speed, offset, _, x in part:
                self.assertTrue(lo <= speed < hi)
                self.assertTrue(1.65 <= 2.+offset-x <= 2.35)

    def test_confirm_holds_out_only_new_cases(self):
        diagnostic = list(cases())[993:]
        suite = list(cases(confirm=True))
        self.assertEqual(len(suite), 2193)
        self.assertEqual(suite[:993], list(history(True)))
        self.assertEqual(suite[993:1593], [('dev_'+name, *args) for name, *args in diagnostic])
        self.assertEqual(Counter(row[0] for row in suite[1593:]), {'fast': 360, 'standard': 240})
        self.assertEqual(len(set((v, 2.+o-x) for _, v, o, _, x in suite)), len(suite))

    def test_second_riser_probe(self):
        cache = archived()
        self.assertNotIn(PROBE, cache)
        case = list(history(True))[PROBE-1]
        pair, rows, steps = paired((PROBE, case, BASELINE, None))
        self.assertEqual(rows[0]['missed_steps'], '2')
        self.assertEqual(steps[1]['rear_command_air_ms'], 0)
        self.assertAlmostEqual(pair['before_rear2_pre_mm'], .756, places=2)
        self.assertTrue(pair['before_third_active'])
        self.assertTrue(pair['before_park_pass'])
        self.assertFalse(pair['before_active_pass'])
        self.assertEqual(summarize([pair])['second_rear_active'], dict(gained=0, lost=0))


if __name__ == '__main__':
    unittest.main()
