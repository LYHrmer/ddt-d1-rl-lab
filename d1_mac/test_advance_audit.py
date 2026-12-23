"""Release-independent checks for D1's 180 ms progress and held-out approach suite."""
from collections import defaultdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import advance_audit as a


class TestAdvanceAudit(unittest.TestCase):
    def test_separate_balanced_and_focus_cases(self):
        old = dict(a.cases(True))
        fresh = dict(a.cases())
        self.assertEqual(len(old), 1622)
        self.assertEqual(list(fresh), list(range(4534, 5014)))
        self.assertEqual(fresh, dict(a.cases()))
        self.assertFalse(set(old) & set(fresh))
        conditions = {s[1:] for s in fresh.values()}
        self.assertEqual(len(conditions), 480)
        self.assertFalse({s[1:] for s in old.values()} & conditions)
        groups = defaultdict(list)
        for i, spec in fresh.items():
            band, speed, offset, seed, start = spec
            self.assertEqual(offset, 0.)
            self.assertEqual(a.metadata(i, spec)['split'], band)
            groups[band, seed].append((speed, 2.-start))
        for band, lo, hi in a.BANDS:
            for seed in (41, 42, 43):
                v, d = np.array(groups[band, seed]).T
                for values, l, h in ((v, lo, hi), (d, 1.65, 2.35)):
                    bins = np.floor(40*(values-l)/(h-l))
                    np.testing.assert_array_equal(np.sort(bins), np.arange(40))

    def test_window_is_relative_to_actuation_not_command_or_contact(self):
        positions = {100:(1., 1.), 120:(1.15, 1.1), 280:(1.3, 1.4), 300:(1.29, 1.04)}
        step = dict(rear_flex_ms=100, rear_edge_ms=None, rear_active=1)
        motion = a.progress(positions, step)
        self.assertEqual((motion['start_ms'], motion['end_ms']), (120, 300))
        self.assertAlmostEqual(motion['rear2_dx180_mm'], 140.)
        self.assertAlmostEqual(motion['rear2_wheel_dx180_mm'], -60.)
        for times, riser in ((positions, step | dict(rear_flex_ms=None)), ({120:(1., 1.)}, step)):
            result = a.progress(times, riser)
            self.assertTrue(all(result[key] is None for key in a.DISTANCES))

    def test_stalled_baseline_and_rerun_match_the_archive(self):
        suite = list(a.cases(True))
        records, sources = a.historical(suite)
        self.assertEqual(set(dict(suite)), set(records))
        self.assertEqual(sum(len(s['checked']) for s in sources), 18)
        self.assertIn(a.PROBE, sources[1]['checked'])
        spec = dict(suite)[a.PROBE]
        pair, rows, steps, motion = a.paired((a.PROBE, spec, a.smooth.BASELINE, records[a.PROBE]))
        self.assertEqual(rows[0]['steps_passed'], 1)
        self.assertIsNone(steps[1]['rear_edge_mm'])
        self.assertGreater(steps[1]['rear_upward_impulse_ns'], 0.)
        self.assertIsNone(pair['before_rear_upward_impulse_ns'])
        self.assertIsNone(pair['delta_rear23_upward_impulse_ns'])
        self.assertEqual((motion[0]['start_ms'], motion[0]['end_ms']), (4200, 4380))
        self.assertAlmostEqual(motion[0]['rear2_dx180_mm'], 51.41981563)
        self.assertAlmostEqual(motion[0]['rear2_wheel_dx180_mm'], 47.26836709)
        stats = a.summarize([pair])
        self.assertEqual(stats['before']['rear2_crossed'], 0)
        self.assertEqual(stats['after']['rear2_crossed'], 1)
        self.assertEqual(stats['both_active_within_lower_rear_upward'], 0)
        self.assertEqual(stats['active_traverse_within_10pct']['gained'], 1)

    def test_cache_rejects_changed_approaches_and_versions(self):
        suite = [(i, (band, (lo+hi)/2, 0., 42, .01))
                 for i, (band, lo, hi) in enumerate(a.BANDS)]
        rows = []
        for case in suite:
            r = dict(**a.metadata(*case), mode='before')
            rows.append((r, [dict(**r, step=n) for n in range(1, 5)], {}))
        cfg = a.fingerprint()
        with tempfile.TemporaryDirectory() as tmp, patch.object(a, '_before', lambda c:rows[c[0]]):
            path = Path(tmp)/'cache.json'
            path.write_text(json.dumps(dict(config=cfg, rows=rows)))
            archive, _ = a.cached(path, suite)
            self.assertEqual(list(archive.values()), rows)
            with self.assertRaises(ValueError):
                a.cached(path, suite[::-1])
            path.write_text(json.dumps(dict(config=cfg | dict(seed=-1), rows=rows)))
            with self.assertRaises(ValueError):
                a.cached(path, suite)


if __name__ == '__main__':
    unittest.main()
