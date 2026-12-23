"""Check height accounting with synthetic pairs and two published approaches."""
import unittest
from unittest.mock import patch

from . import height_audit as audit


class HeightAuditTests(unittest.TestCase):
    def test_case_ids_across_scopes(self):
        stand_in = [('fast', .775, 0., 41, .1), ('standard', .65, 0., 42, -.1)]
        original = audit.fast.sampled
        def sample(seed):
            return stand_in if seed == 83591 else original(seed)
        with patch.object(audit.fast, 'sampled', sample):
            prior = list(audit.cases('history'))
            fresh = list(audit.cases('fresh'))
            self.assertEqual(len(prior), 2193)
            self.assertTrue(all(case[0].startswith('old_') for _, case in prior))
            self.assertEqual(fresh, list(enumerate(stand_in, 2194)))
            self.assertEqual(prior + fresh, list(audit.cases()))

    def test_previous_fast_policy_is_reference(self):
        cache = audit.archived()
        prior = dict(audit.cases('history'))
        for index, mm2, mm3 in [(764, 38.4098, 41.7224), (1710, 36.4853, 35.6444)]:
            with self.subTest(case=index):
                self.assertNotIn(index, cache)
                row, episodes, steps = audit.paired((index, prior[index], audit.BASELINE, None))
                self.assertTrue(all(r['split'] == 'history' for r in episodes + steps))
                self.assertAlmostEqual(row['before_rear2_pre_mm'], mm2, places=3)
                self.assertAlmostEqual(row['before_rear3_pre_mm'], mm3, places=3)
                self.assertFalse(row['both_higher'])
                self.assertTrue(all(row['delta_'+k] == 0 for k in audit.fast.MEASURES))

    def test_pairwise_median_and_joint_improvement(self):
        rows = []
        for before, after, other in [(20, 70, 1), (40, 45, -1), (60, 50, 2)]:
            p = dict(both_higher=int(after > before and other > 0), both_longer=0)
            for key in (*audit.fast.FLAGS, 'steps_active'):
                p['before_'+key] = p['after_'+key] = 1
            for key in audit.fast.MEASURES:
                p['before_'+key] = before
                if key.endswith('_ms'):
                    p['after_'+key] = before
                else:
                    p['after_'+key] = after if key == 'rear2_pre_mm' else before+other
                p['delta_'+key] = p['after_'+key]-before
            rows.append(p)
        stats = audit.summarize(rows)
        self.assertEqual(stats['delta']['rear2_pre_mm']['median'], 5)
        self.assertEqual(stats['delta']['rear2_pre_mm']['lower'], 1)
        self.assertEqual(stats['both_higher_rate'], 1/3)


if __name__ == '__main__':
    unittest.main()
