"""Reverse the published hard comparison to verify both original stalls."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from . import continuous_trace as trace
from .hard_trace import BASELINE as EFFICIENT


class ContinuousTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved, cls.rows, cls.png = {}, {}, {}
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            cls.reports = trace.diagnose(out, EFFICIENT)
            for case in (6758, 6698):
                cls.saved[case] = json.loads((out/f'trace{case}.json').read_text())
                cls.png[case] = (out/f'trace{case}.png').read_bytes()[:8]
                with (out/f'trace{case}.csv').open(newline='') as stream:
                    cls.rows[case] = list(csv.DictReader(stream))

    def test_match_frozen_pair_and_sensor_seed(self):
        self.assertEqual(self.saved, self.reports)
        for case, source, suite, n in ((6758,'geometry','terrain',3),(6698,'local','combined',2)):
            report = self.reports[case]
            self.assertEqual(self.png[case], b'\x89PNG\r\n\x1a\n')
            self.assertEqual(report['targets'], [f'front{n+1}',f'rear{n}'])
            path = trace.BASELINE.parent.parent/'audit'/source
            with (path/'episodes.csv').open(newline='') as stream:
                archive = {r['mode']:r for r in csv.DictReader(stream)
                           if r['suite']==suite and int(r['case'])==case}
            with (path/'risers.csv').open(newline='') as stream:
                steps = {(r['mode'],int(r['step'])):r for r in csv.DictReader(stream)
                         if r['suite']==suite and int(r['case'])==case}
            for mode, old in (('before','after'),('after','before')):
                r = report[mode]
                for key in ('start','speed','seed','noise_seed','sensor_seed','tread2_mm','rise3_mm'):
                    self.assertEqual(report['meta'][key], float(archive[old][key]))
                for key in ('active_pass','park_pass','steps_passed','max_pitch_deg','camera_frames','dropped_frames'):
                    self.assertAlmostEqual(r[key], float(archive[old][key]))
                for axle, j in (('front',n+1),('rear',n)):
                    for k in ('flex_ms','loaded_ms','edge_mm','edge_ms','upward_impulse_ns'):
                        value = steps[old,j][axle+'_'+k]
                        self.assertAlmostEqual(r[f'{axle}{j}_{k}'], float(value) if value else None)
            self.assertEqual(report['before']['uncrossed_step'], n)
            self.assertEqual(report['before']['crossed_steps'], n-1)
            self.assertEqual(report['after']['active_pass'], 1)
        meta = self.reports[6698]['meta']
        self.assertEqual((meta['noise_seed'], meta['sensor_seed']), (261826014,262016022))
        self.assertEqual(self.reports[6698]['before']['dropped_frames'], 20)

    def test_reconstruct_window_from_physics_samples(self):
        for case, report in self.reports.items():
            front, rear = report['targets']
            for mode in ('before', 'after'):
                r = report[mode]
                clip = [t for t in self.rows[case] if t['mode']==mode]
                self.assertEqual([int(t['relative_ms']) for t in clip], list(range(-300,501,2)))
                w = [t for t in clip if t['in_dx180']=='1']
                self.assertEqual([int(t['time_ms']) for t in w],
                                 list(range(r[rear+'_flex_ms']+20,r[rear+'_flex_ms']+200,2)))
                self.assertAlmostEqual(r[rear+'_dx180_mm'], 2.*sum(float(t['vx_mps']) for t in w))
                for axle, key in (('front',front),('rear',rear)):
                    self.assertAlmostEqual(r[key+'_tread180_ns'], .002*sum(float(t[key+'_tread_n']) for t in w))
                    self.assertAlmostEqual(r[key+'_jx180_ns'], .002*sum(float(t[key+'_fx_n']) for t in w))
                    self.assertAlmostEqual(r[axle+'_mean_wheel_delta180_rad_s'],
                                           sum(float(t[axle+'_wheel_delta_rad_s']) for t in w)/90.)
                    tick = r[key+'_flex_ms']+20
                    onset = next(t for t in clip if int(t['time_ms'])==tick)
                    self.assertGreater(float(onset[axle+'_flex_rad']), .05)

    def test_contact_timing_and_previous_missing_contact(self):
        a, b = (self.reports[case]['before'] for case in (6758,6698))
        self.assertEqual(a['front4_force_start_ms']-a['start_ms'], 4)
        self.assertEqual(b['front3_force_start_ms']-b['start_ms'], -10)
        self.assertAlmostEqual(a['rear3_dx180_mm'], 39.1095275, places=5)
        self.assertAlmostEqual(b['rear2_dx180_mm'], 50.6376708, places=5)
        self.assertLess(b['front3_jx_ns'], b['front3_jx180_ns'])
        for n in (2, 3):
            steps = [{}]*(n-2)+[dict(rear_loaded_ms=3900),dict(rear_flex_ms=None,rear_first_ms=None)]
            self.assertEqual(trace.rear_issue(dict(rear_flex_times_ms='[3700,4300]'),steps,n),4300)
            self.assertIsNone(trace.rear_issue(dict(rear_flex_times_ms='[3700]'),steps,n))


if __name__ == '__main__':
    unittest.main()
