"""Verify the D1 speed thresholds, independent integration and historical #5180 trace."""
import csv
import math
import unittest

from . import drive_speed as s


def reference(command, samples):
    duration = sum(dt for _,dt in samples)
    return dict(traverse_s=duration,
                traverse_mps=sum(v*dt for v,dt in samples)/duration,
                traverse_min_mps=min(v for v,_ in samples),
                traverse_max_mps=max(v for v,_ in samples),
                traverse_rmse_mps=math.sqrt(sum((v-command)**2*dt for v,dt in samples)/duration))


class TestDriveSpeed(unittest.TestCase):
    def test_fractional_endpoints_and_thresholds(self):
        times = [.001, .004, .006, .0095]
        samples = [(v, s.overlap(t, times)) for t,v in enumerate([1.2, 1.1, .9, .1, -.2])]
        stats = s.integrate(1., samples, reference(1., samples))
        self.assertAlmostEqual(stats['over_ms'], 1.)
        self.assertAlmostEqual(stats['under_ms'], 3.5)
        self.assertAlmostEqual(stats['near_stop_ms'], 1.5)
        self.assertAlmostEqual(stats['reverse_ms'], 1.5)
        self.assertAlmostEqual(stats['in_band_pct'], 100.*4./8.5)
        self.assertAlmostEqual(stats['excess_m'], .1*.001)
        self.assertAlmostEqual(stats['excess_mps'], .1/8.5)
        self.assertAlmostEqual(stats['excess_pct'], 100.*.1/8.5)
        self.assertAlmostEqual(stats['deficit_mps'], (.8*2.+1.1*1.5)/8.5)
        self.assertAlmostEqual(sum(stats[k] for k in ('over_pct','under_pct','in_band_pct')), 100.)

    def test_incomplete_window_and_misaligned_records(self):
        self.assertEqual(s.integrate(.55, [], dict(traverse_s=None)), dict.fromkeys(s.SPEED))
        samples = [(.4,.002), (.55,.001), (.68,.0015)]
        ref = reference(.55, samples)
        with self.assertRaises(AssertionError):
            s.integrate(.55, samples[1:], ref)
        with self.assertRaises(AssertionError):
            s.integrate(.55, samples, ref | dict(traverse_mps=.55))
        with self.assertRaises(ValueError):
            s.integrate(.55, [(.55,.004)], ref)

    def test_paired_distribution_uses_equal_weight_per_traverse(self):
        def make(i, mode, value):
            return dict(case=i, mode=mode, peak_overspeed=int(bool(value)),
                        **dict.fromkeys(s.SUMMARY, value))
        rows = [make(1,'before',24.), make(2,'before',14.),
                make(2,'after',20.), make(1,'after',None)]
        result = s.summarize(rows)
        self.assertEqual(result['before']['over_pct']['mean'], 19.)
        self.assertEqual(result['after']['excess_mps']['missing'], 1)
        self.assertEqual(result['delta']['under_pct']['mean'], 6.)
        self.assertEqual(result['before']['any_overspeed'], 2)
        with self.assertRaises(ValueError):
            s.summarize(rows+[rows[0]])

    def test_5180_reproduces_published_velocities(self):
        i = s.audit.PROBE
        spec = dict(s.audit.cases(True))[i]
        meta = s.audit.metadata(i, spec)
        row = s.measure((s.audit.BASELINE, meta, 'before'))
        with (s.audit.ROOT/'episodes.csv').open(newline='') as f:
            ref, = [r for r in csv.DictReader(f) if int(r['case']) == i and r['mode']=='after']
        s.verify(row, ref)
        with self.assertRaises(ValueError):
            s.verify(row, ref | dict(traverse_min_mps='0'))
        with (s.audit.ROOT/'trace5180.csv').open(newline='') as f:
            trace = [float(r['vx_mps']) for r in csv.DictReader(f) if r['mode']=='after']
        self.assertTrue(trace)
        self.assertAlmostEqual(row['near_stop_ms'], 2.*sum(v < .1 for v in trace))
        self.assertAlmostEqual(row['reverse_ms'], 2.*sum(v < 0. for v in trace))
        self.assertAlmostEqual(row['over_pct']+row['under_pct']+row['in_band_pct'], 100.)
        self.assertAlmostEqual(row['excess_mps']*row['traverse_s'], row['excess_m'])
        self.assertGreater(row['near_stop_ms'], row['reverse_ms'])
        self.assertGreater(row['reverse_ms'], 0.)


if __name__ == '__main__':
    unittest.main()
