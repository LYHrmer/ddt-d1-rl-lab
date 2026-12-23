"""Load transfer, impulse signs and timing against the archived #6082 pair."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from . import transfer_trace as trace
from .robust_env import BASELINE as ELEVATION


class TransferTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reverse the published pair to exercise the known stall and a known success.
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            cls.report = trace.diagnose(out, ELEVATION)
            cls.saved = json.loads((out/'trace6082.json').read_text())
            cls.png = (out/'trace6082.png').read_bytes()[:8]
            with (out/'trace6082.csv').open(newline='') as f:
                cls.rows = list(csv.DictReader(f))

    def test_historical_pair(self):
        self.assertEqual(self.report, self.saved)
        self.assertEqual(self.png, b'\x89PNG\r\n\x1a\n')
        with (trace.BASELINE.parent.parent/'audit/episodes.csv').open(newline='') as f:
            archive = {r['mode']:r for r in csv.DictReader(f)
                       if r['suite']=='terrain' and r['case']=='6082'}
        for mode, original in (('before','after'), ('after','before')):
            old, result = archive[original], self.report[mode]
            for k in ('speed','start','seed','noise_seed','tread2_mm','rise3_mm'):
                self.assertEqual(float(old[k]), self.report['meta'][k])
            for k in ('active_pass','park_pass','steps_passed','most_edges','max_pitch_deg',
                      'rear2_dx180_mm','rear2_wheel_dx180_mm','front3_jx_ns',
                      'front3_upward_impulse_ns','front3_edge_mm'):
                self.assertAlmostEqual(result[k], float(old[k]))
            self.assertAlmostEqual(result['rear2_upward_impulse_ns'], float(old['rear2_accumulated_ns']))
        failed, passed = self.report['before'], self.report['after']
        self.assertIsNone(failed['rear2_edge_mm'])
        self.assertIsNone(failed['rear2_edge_ms'])
        self.assertLess(failed['front3_jx_ns'], -30.)
        self.assertGreater(failed['rear2_upward_impulse_ns'], 90.)
        self.assertGreater(passed['rear2_edge_mm'], 0.)
        self.assertEqual(passed['rear2_edge_ms'], 5500)

    def test_time_axis_support_and_impulses(self):
        self.assertEqual(len(self.rows), 902)
        for mode, gap, longest in (('before',166,98), ('after',52,52)):
            result = self.report[mode]
            rows = [r for r in self.rows if r['mode']==mode]
            self.assertEqual([int(r['time_ms']) for r in rows], list(range(5100,6001,2)))
            w = [r for r in rows if r['in_dx180']=='1']
            self.assertEqual(len(w), 90)
            self.assertEqual(int(w[0]['time_ms']), result['rear2_flex_ms']+20)
            self.assertAlmostEqual(result['rear2_dx180_mm'], 2.*sum(float(r['vx_mps']) for r in w))
            self.assertEqual(result['no_tread180_ms'], gap)
            self.assertEqual(result['longest_no_tread180_ms'], longest)
            for axle in ('front','rear'):
                load = [float(r[axle+'_tread_n']) for r in w]
                self.assertGreaterEqual(min(load), 0.)
                self.assertAlmostEqual(result[axle+'_tread180_ns'], .002*sum(load))
            # For these two archived policies all relevant impacts fall inside the clip.
            for edge in ('front3','rear2'):
                for component, key in (('fx','jx_ns'), ('fz','upward_impulse_ns')):
                    impulse = .002*sum(float(r[f'{edge}_{component}_n']) for r in rows)
                    self.assertAlmostEqual(result[f'{edge}_{key}'], impulse)
        self.assertAlmostEqual(self.report['before']['front_tread180_ns'], 2.367941)
        self.assertAlmostEqual(self.report['after']['front_tread180_ns'], 60.5191821)

    def test_unloaded_intervals(self):
        self.assertEqual(trace.longest_ms([]), 0)
        self.assertEqual(trace.longest_ms([False]*5), 0)
        self.assertEqual(trace.longest_ms([True,False,True,True,True]), 6)


if __name__ == '__main__':
    unittest.main()
