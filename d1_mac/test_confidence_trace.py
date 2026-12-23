"""Third rear lift timing, target support, and a stalled run with no rear contact."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from . import confidence_trace as trace
from .transfer_policy import BASELINE as ROBUST


class ConfidenceTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Published transfer #6350 stalled. The earlier robust policy passed it.
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            cls.report = trace.diagnose(out, ROBUST)
            cls.saved = json.loads((out/'trace6350.json').read_text())
            cls.png = (out/'trace6350.png').read_bytes()[:8]
            with (out/'trace6350.csv').open(newline='') as stream:
                cls.rows = list(csv.DictReader(stream))

    def test_reference_approach_and_contact(self):
        self.assertEqual(self.report, self.saved)
        self.assertEqual(self.png, b'\x89PNG\r\n\x1a\n')
        with (trace.BASELINE.parent.parent/'audit/episodes.csv').open(newline='') as stream:
            archive = {r['mode']:r for r in csv.DictReader(stream)
                       if r['suite']=='combined' and r['case']=='6350'}
        for mode, original in (('before','after'), ('after','before')):
            old, result = archive[original], self.report[mode]
            for k in ('speed','start','seed','noise_seed','sensor_seed','tread3_mm','rise4_mm'):
                self.assertEqual(float(old[k]), self.report['meta'][k])
            for k in ('active_pass','steps_passed','most_edges','max_pitch_deg',
                      'camera_frames','dropped_frames'):
                self.assertAlmostEqual(result[k], float(old[k]))
        failed, passed = self.report['before'], self.report['after']
        self.assertEqual(failed['rear3_flex_ms'], 4440)
        self.assertEqual(failed['front4_force_start_ms'], 4462)
        self.assertIsNone(failed['rear3_edge_ms'])
        self.assertIsNone(failed['rear3_loaded_ms'])
        self.assertEqual(failed['rear3_upward_impulse_ns'], 0.)
        self.assertLess(failed['rear3_peak_x_mm'], -100.)
        self.assertAlmostEqual(failed['front4_jx_ns'], -750.3996968, places=5)
        self.assertAlmostEqual(failed['rear3_dx180_mm'], 47.081625, places=5)
        self.assertAlmostEqual(passed['rear3_dx180_mm'], 104.291939, places=5)
        self.assertEqual(passed['rear3_loaded_ms'], 4600)

    def test_target_treads_and_window(self):
        for mode in ('before','after'):
            result = self.report[mode]
            rows = [r for r in self.rows if r['mode']==mode]
            self.assertEqual([int(r['time_ms']) for r in rows], list(range(4100,5101,2)))
            w = [r for r in rows if r['in_dx180']=='1']
            self.assertEqual(len(w), 90)
            self.assertEqual(int(w[0]['time_ms']), result['rear3_flex_ms']+20)
            self.assertAlmostEqual(result['rear3_dx180_mm'], 2*sum(float(r['vx_mps']) for r in w))
            self.assertAlmostEqual(result['front4_jx180_ns'], .002*sum(float(r['front4_fx_n']) for r in w))
            for key in ('front','rear','front4','rear3'):
                impulse = .002*sum(float(r[key+'_tread_n']) for r in w)
                self.assertAlmostEqual(impulse, result[key+'_tread180_ns'])
            self.assertGreaterEqual(result['no_target_tread180_ms'], result['no_tread180_ms'])
        failed = self.report['before']
        self.assertEqual((failed['no_target_tread180_ms'], failed['no_tread180_ms']), (180,68))
        self.assertGreater(failed['front_tread180_ns'], 100.)
        self.assertEqual(failed['front4_tread180_ns'], 0.)
        self.assertGreater(self.report['after']['front4_tread180_ns'], 30.)

    def test_missing_contact_uses_only_observed_retraction(self):
        steps = [{}, dict(rear_loaded_ms=4130), dict(rear_first_ms=None, rear_flex_ms=None)]
        row = dict(rear_flex_times_ms='[3520,3980]')
        self.assertIsNone(trace.rear_issue(row, steps))
        row['rear_flex_times_ms'] = '[3520,3980,4440,5400]'
        self.assertEqual(trace.rear_issue(row, steps), 4440)
        steps[2]['rear_first_ms'] = 4300
        self.assertIsNone(trace.rear_issue(row, steps))


if __name__ == '__main__':
    unittest.main()
