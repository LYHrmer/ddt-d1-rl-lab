"""Checks for independent elevation tests, ablation and historical D1 measurements."""
from collections import defaultdict
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from . import elevation_audit as a
from .elevation_policy import initial, save


class TestElevationAudit(unittest.TestCase):
    def test_approach_stratification_and_probe_identity(self):
        fresh = dict(a.cases())
        self.assertEqual(list(fresh), list(range(5974, 6070)))
        self.assertEqual(fresh, dict(a.cases()))
        self.assertEqual(a.SEED, 261506)
        prior = dict([*a.drive.cases(), *a.drive.cases(True)])
        conditions = {s[1:] for s in fresh.values()}
        self.assertEqual(len(conditions), 96)
        self.assertFalse(conditions & {s[1:] for s in prior.values()})
        groups = defaultdict(list)
        for band, v, offset, seed, x in fresh.values():
            self.assertEqual(offset, 0.)
            groups[band, seed].append((v, 2.-x))
        for band, lo, hi in a.BANDS:
            near, far = (1.86, 1.92) if band == 'focus' else (1.65, 2.35)
            for seed in (41, 42, 43):
                speeds, distances = np.array(groups[band, seed]).T
                for values, l, h in ((speeds, lo, hi), (distances, near, far)):
                    bins = np.floor(8*(values-l)/(h-l))
                    np.testing.assert_array_equal(np.sort(bins), np.arange(8))
        history = dict(a.cases(True))
        self.assertEqual(set(history), {5180, 4706, 5453, 3353})
        for i, spec in history.items():
            self.assertEqual(spec, ('history', *prior[i][1:]))

    def test_map_control_retains_detector_and_other_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            learned = Path(tmp)/'learned.npz'
            save(learned, initial())
            fingerprint = a.digest(learned)
            dest = a.map_weights(learned, Path(tmp)/'map.npz')
            self.assertEqual(a.digest(learned), fingerprint)
            with np.load(learned, allow_pickle=False) as f, np.load(dest, allow_pickle=False) as g:
                self.assertEqual(set(f), set(g))
                self.assertGreater(np.count_nonzero(f['elevation']), 0)
                for k in f:
                    expected = np.zeros_like(f[k]) if k == 'elevation' else f[k]
                    np.testing.assert_array_equal(g[k], expected)
            self.assertTrue(a.TimingDriver(42, dest, d435=True).uses_grid)
            with self.assertRaises(ValueError):
                a.map_weights(learned, learned)
            with self.assertRaises(ValueError):
                a.map_weights(a.BASELINE, dest)

    def test_historical_impulse_and_missing_crossings(self):
        results, pairs = {}, []
        for spec in a.cases(True):
            meta = a.metadata(*spec)
            measured = a.measure((a.BASELINE, 'before', meta))
            results[spec[0], 'before'] = measured
            row, steps, motion = measured
            self.assertEqual(row['rear2_wheel_dx180_mm'], motion['rear2_wheel_dx180_mm'])
            self.assertEqual(row['rear2_accumulated_ns'], steps[1]['rear_upward_impulse_ns'])
            if spec[0] in (4706, 5453):
                self.assertFalse(row['active_pass'])
                self.assertIsNone(row['rear2_edge_mm'])
                self.assertIsNone(row['rear2_upward_impulse_ns'])
                self.assertGreater(row['rear2_accumulated_ns'], 0.)
                self.assertIsNone(row['near_stop_ms'])
            pairs.append(a.paired(meta, row, row))
        a.check_history(results)
        s = a.summarize(pairs, pairs, pairs)
        self.assertEqual(s['trials'], 4)
        self.assertEqual(s['before']['active_pass'], 2)
        self.assertEqual(s['before'], s['map'])
        self.assertEqual(s['after']['rear2_accumulated_ns']['valid'], 4)
        self.assertEqual(s['delta']['rear2_edge_mm']['missing'], 2)
        self.assertEqual(s['ablation']['after_minus_map']['active_pass'], dict(gained=0, lost=0))
        self.assertNotIn('map', a.summarize(pairs))
        json.dumps(s, allow_nan=False)

    def test_false_lift_uses_knee_threshold_not_wheel_or_small_residual(self):
        correction = np.array([.005, -.009, .04, .001, -.021, -.06])
        driver = SimpleNamespace(lift=SimpleNamespace(correction=correction))
        driver.step = lambda tick, delta:(0., delta, [])
        recorder = a.RouteRecorder(driver, 'after')
        recorder.step(0, correction)
        recorder.step(1, np.array([0., -.05, 1., 0., 0., 0.]))
        self.assertEqual(recorder.flex, dict(front=[], rear=[]))
        self.assertEqual(recorder.wheel_correction, .06)
        self.assertEqual(recorder.knee_correction, .021)
        recorder.step(2, np.array([0., 0., 0., 0., -.051, 0.]))
        self.assertEqual(recorder.flex['rear'], [40])
        self.assertEqual(recorder.knee_retract, .051)

    def test_route_specific_scoring_and_brake_schedule(self):
        routes = list(a.routes())
        self.assertEqual(len(routes), 12)
        for meta in routes:
            travel = 8.5 if meta['kind'] in ('mixed','plain') else 5.
            self.assertEqual(meta['brake_tick'], a.START+round(travel/meta['speed']/a.DT))
        for kind in ('flat', 'single'):
            spec = next(r for r in routes if r['kind']==kind and r['seed']==42)
            row, steps = a.run_route((a.BASELINE, 'before', spec))
            self.assertTrue(row['park_pass'])
            self.assertGreater(row['traveled_m'], 4.5)
            if kind=='flat':
                self.assertFalse(steps)
                self.assertIsNone(row['active_pass'])
                self.assertEqual(row['false_lift'], 0)
            else:
                self.assertEqual(len(steps), 1)
                self.assertAlmostEqual(steps[0]['rise_mm'], 40.)
                self.assertIsNone(row['false_lift'])


if __name__ == '__main__':
    unittest.main()
