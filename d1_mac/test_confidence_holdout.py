"""Check split isolation and controlled perturbations without evaluating held-out policies."""
from collections import Counter
import unittest

from . import confidence_audit as previous, confidence_holdout as h


class TestConfidenceHoldout(unittest.TestCase):
    def test_distinct_approaches_and_seeds(self):
        old = list(previous.cases())
        clean = list(h.cases('clean'))
        self.assertEqual(h.SEED, 261826)
        self.assertEqual([r['case'] for r in clean], list(range(6556,6652)))
        self.assertEqual(Counter((r['split'],r['seed']) for r in clean),
                         {(b,s):8 for b,*_ in previous.BANDS for s in (41,42,43)})
        for key in ('case','noise_seed','sensor_seed'):
            ids = {r[key] for r in clean}
            self.assertEqual(len(ids), 96)
            self.assertTrue(ids.isdisjoint(r[key] for r in old))
        self.assertTrue({(r['speed'],r['start']) for r in clean}.isdisjoint(
            (r['speed'],r['start']) for r in old))

    def test_five_matched_suites(self):
        self.assertEqual(h.SCENARIOS, ('clean','sensor','depth','terrain','combined'))
        self.assertEqual(len({(r['suite'],r['case']) for r in h.cases()}), 480)
        for group in zip(*(h.cases(s) for s in h.SCENARIOS), strict=True):
            c,s,d,t,b = group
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

    def test_no_archive_or_incomplete_groups(self):
        with self.assertRaises(ValueError):
            list(h.cases('prior_combined'))
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            h.grouped(list(h.cases('clean'))[:-1])


if __name__ == '__main__':
    unittest.main()
