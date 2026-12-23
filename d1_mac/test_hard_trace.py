"""Verify #6570 against the efficient archive and a known successful controller."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from . import hard_trace as trace
from .transfer_policy import BASELINE as ROBUST


class HardTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            cls.report = trace.diagnose(out, ROBUST)
            cls.saved = json.loads((out/'trace6570.json').read_text())
            cls.png = (out/'trace6570.png').read_bytes()[:8]
            with (out/'trace6570.csv').open(newline='') as f:
                cls.rows = list(csv.DictReader(f))

    def test_replay_matches_archived_after_arm(self):
        self.assertEqual(self.saved, self.report)
        self.assertEqual(self.png, b'\x89PNG\r\n\x1a\n')
        self.assertNotEqual(self.report['after_sha256'], self.report['before_sha256'])
        with (trace.BASELINE.parent.parent/'common/episodes.csv').open(newline='') as f:
            archive = {r['suite']:r for r in csv.DictReader(f)
                       if r['case']=='6570' and r['mode']=='after'}
        for suite in trace.SUITES:
            old, group = archive[suite], self.report[suite]
            for field in ('speed', 'start', 'seed', 'noise_seed', 'sensor_seed', 'distance_m',
                          'tread1_mm', 'tread2_mm', 'tread3_mm', 'rise3_mm', 'rise4_mm'):
                self.assertEqual(float(old[field]), group['meta'][field])
            for key in ('active_pass', 'park_pass', 'steps_passed', 'most_edges',
                        'max_pitch_deg', 'camera_frames', 'dropped_frames'):
                self.assertAlmostEqual(float(old[key]), group['before'][key])
            self.assertEqual(group['before']['crossed_steps'], 2)
            self.assertEqual(group['before']['steps_passed'], 1)
            self.assertEqual(group['after']['active_pass'], 1)
            self.assertEqual(group['after']['crossed_steps'], 4)

    def test_distinguish_failed_handover_from_landing_on_old_tread(self):
        noisy = self.report['combined']['before']
        quiet = self.report['terrain']['before']
        self.assertEqual((noisy['dropped_frames'], quiet['dropped_frames']), (14, 0))
        self.assertEqual((noisy['start_ms'], quiet['start_ms']), (4900, 4920))
        self.assertEqual((noisy['front4_force_start_ms'], quiet['front4_force_start_ms']), (4916, 4940))
        self.assertEqual(noisy['front4_loaded_ms'], noisy['end_ms'])
        self.assertIsNone(quiet['front4_loaded_ms'])
        self.assertIsNone(quiet['rear3_first_ms'])
        self.assertEqual(noisy['no_tread180_ms'], 180)
        self.assertEqual(quiet['no_tread180_ms'], 60)
        self.assertGreater(quiet['front3_tread180_ns'], 110.)
        self.assertGreater(quiet['front_tread_jx180_ns'], 80.)
        self.assertAlmostEqual(quiet['front4_jx180_ns'], -130.1847571, places=5)
        self.assertAlmostEqual(noisy['rear3_dx180_mm'], 44.0922228, places=5)
        for suite in trace.SUITES:
            failed, passed = self.report[suite]['before'], self.report[suite]['after']
            self.assertEqual(failed['no_target_tread180_ms'], 180)
            self.assertIsNone(failed['rear3_edge_ms'])
            self.assertLess(failed['front4_start_clear_mm'], 0.)
            self.assertGreater(failed['max_clear180_mm'], 60.)
            self.assertLess(failed['rear3_peak_x180_mm'], -50.)
            self.assertEqual(passed['front4_jx180_ns'], 0.)
            self.assertLess(passed['no_target_tread180_ms'], 100)
            self.assertGreater(passed['rear3_dx180_mm'], 90.)

    def test_reconstruct_integrals_from_each_physics_window(self):
        for suite in trace.SUITES:
            for mode in ('before', 'after'):
                r = self.report[suite][mode]
                rows = [t for t in self.rows if t['scenario']==suite and t['mode']==mode]
                self.assertEqual([int(t['relative_ms']) for t in rows], list(range(-300,501,2)))
                w = [t for t in rows if t['in_dx180']=='1']
                self.assertEqual([int(t['time_ms']) for t in w],
                                 list(range(r['rear3_flex_ms']+20, r['rear3_flex_ms']+200, 2)))
                self.assertAlmostEqual(r['rear3_dx180_mm'], 2.*sum(float(t['vx_mps']) for t in w))
                for key in ('front3', 'front4', 'rear2', 'rear3', 'front', 'rear'):
                    load = .002*sum(float(t[key+'_tread_n']) for t in w)
                    self.assertAlmostEqual(load, r[key+'_tread180_ns'])
                for key in ('front4', 'front_tread', 'rear_tread'):
                    impulse = .002*sum(float(t[key+'_fx_n']) for t in w)
                    self.assertAlmostEqual(impulse, r[key+'_jx180_ns'])
                unloaded = sum(float(t['front4_tread_n'])+float(t['rear3_tread_n'])==0. for t in w)
                self.assertEqual(2*unloaded, r['no_target_tread180_ms'])


if __name__ == '__main__':
    unittest.main()
