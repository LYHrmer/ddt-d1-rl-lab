"""Check pairing, missing values and stratified IDs on historical and synthetic data."""
import unittest
from unittest.mock import patch

from . import clear_audit as audit


class ClearAuditTests(unittest.TestCase):
    def test_regression_coverage(self):
        prior = dict(audit.cases('history'))
        sample = dict(audit.cases('regression'))
        self.assertEqual(len(prior), 2793)
        self.assertEqual(len(sample), 700)
        self.assertTrue(set(audit.PROBES).union(range(2194, 2794)) <= sample.keys())
        self.assertTrue(all(prior[k] == case for k, case in sample.items()))
        stand_in = ('fast', .79, 0., 41, .1)
        with patch.object(audit.fast_audit, 'sampled', return_value=[stand_in]) as mock:
            self.assertEqual(list(audit.cases()), [(2794, stand_in)])
            mock.assert_called_once_with(94783)

    def test_missing_crossings_do_not_become_zeros(self):
        def synthetic(before, after):
            pair = {}
            for mode, edges in (('before', before), ('after', after)):
                pair.update({mode+'_'+k: 0 for k in (*audit.FLAGS, 'steps_active', *audit.MEASURES)})
                pair[mode+'_rear2_edge_mm'], pair[mode+'_rear3_edge_mm'] = edges
            audit.differences(pair)
            return pair

        rows = [synthetic((-1., 0.), (0., 1.)), synthetic((1., 2.), (2., 1.)),
                synthetic((None, 1.), (5., None))]
        stats = audit.summarize(rows)
        self.assertEqual(stats['before']['rear2_edge_mm']['missing'], 1)
        self.assertEqual(stats['after']['rear3_edge_mm']['valid'], 2)
        self.assertEqual(stats['after']['rear2_edge_mm']['positive_rate'], 2/3)
        self.assertEqual(stats['delta']['rear2_edge_mm']['median'], 1.)
        self.assertIsNone(rows[2]['both_higher'])
        self.assertEqual(stats['both_higher_missing'], 1)
        self.assertEqual(stats['both_higher_rate'], .5)
        empty = audit.distribution([None, None])
        self.assertIsNone(empty['median'])
        self.assertIsNone(empty['positive_rate'])

    def test_identical_policies_on_published_probe(self):
        case = dict(audit.cases('regression'))[764]
        pair, rows, steps = audit.paired((764, case, audit.BASELINE))
        self.assertEqual([r['mode'] for r in rows], ['before', 'after'])
        self.assertEqual(len(steps), 8)
        self.assertEqual(steps[1]['rear_support_ms'], pair['before_rear2_support_ms'])
        self.assertTrue(pair['before_rear2_support_ms'] > 0)
        self.assertAlmostEqual(pair['before_rear3_edge_mm'], -3.308, places=2)
        self.assertTrue(all(pair['delta_'+key] == 0 for key in audit.MEASURES))
        self.assertEqual(pair['both_higher'], 0)


if __name__ == '__main__':
    unittest.main()
