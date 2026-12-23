"""Cross-check stored paired measurements, the 3-D player and load-transfer controls."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from .d435_run import digest
from .transfer_audit import BASELINE, HIT, SUITES, cases
from .transfer_controls import ARMS

ROOT = Path(__file__).parent/'results/transfer'


def read_csv(path):
    with (ROOT/path).open(newline='') as f:
        return list(csv.DictReader(f))


def report(path):
    return json.loads((ROOT/path).read_text())


class TransferReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = read_csv('audit/episodes.csv')
        cls.summary = report('audit/summary.json')
        cls.episodes = {(r['suite'],int(r['case']),r['mode']):r for r in rows}
        cls.demo = report('demo.json')
        cls.trace = report('trace/trace6082.json')
        cls.controls = report('trace/controls.json')

    def test_release_is_paired(self):
        for data in (self.summary,self.demo,self.trace,self.controls):
            self.assertEqual(data['before_sha256'],digest(BASELINE))
            self.assertEqual(data['after_sha256'],digest(ROOT/'fit/final.npz'))
        self.assertEqual(len(self.episodes),2*self.summary['trials'])
        for suite in SUITES:
            expected = list(cases(suite))
            totals = self.summary[suite]
            self.assertEqual(len(expected),totals['trials'])
            success = []
            for m in expected:
                arms = [self.episodes[suite,m['case'],a] for a in ('before','after')]
                for row in arms:
                    for key in ('start','speed','seed','sensor_seed','noise_seed','window_m'):
                        self.assertEqual(float(row[key]),m[key])
                if all(int(r[HIT]) for r in arms):
                    success.append(arms)
            self.assertEqual(len(success),totals['shared_hit'])
            if success:
                for i,a in enumerate(('before','after')):
                    for metric in ('rear_upward_impulse_ns','abs_bias_pct','rear2_edge_mm','rear3_edge_mm'):
                        self.assertAlmostEqual(totals[a][metric]['mean'],
                                               np.mean([float(pair[i][metric]) for pair in success]))

    def test_three_replays_match_the_audit_and_trace(self):
        for key,name in [('noise','old_terrain'),('local','old_combined'),('clean','old_clean')]:
            for mode in ('before','after'):
                row = self.episodes[name,6082,mode]
                result = self.demo['scenes'][key][mode]['result']
                for k in ('steps_passed','steps_active','active_pass','park_pass','rear2_dx180_mm','traverse_mps',
                          'front3_jx_ns','camera_frames','dropped_frames','x_end','rear2_accumulated_ns'):
                    self.assertEqual(result[k],float(row[k]) if row[k] else None)
                if key=='noise':
                    for k in ('rear2_dx180_mm','no_tread180_ms','front_tread180_ns','rear_tread180_ns'):
                        self.assertAlmostEqual(result[k],self.trace[mode][k])
                    loads = [r for r in read_csv('trace/trace6082.csv') if r['mode']==mode]
                    np.testing.assert_array_equal(result['tread'],[[float(r[k+'_tread_n']) for k in ('front','rear')]
                                                                    for r in loads])

    def test_transfer_controls_use_the_same_cases(self):
        rows = read_csv('trace/controls.csv')
        self.assertEqual(len(rows),len(ARMS)*51)
        for mode in ARMS:
            group = [r for r in rows if r['mode']==mode]
            self.assertEqual(len(set(r['case'] for r in group)),51)
            self.assertEqual(int(group[0]['case']),6082)
            self.assertEqual(sum(int(r['hit']) for r in group[1:]),self.controls[mode]['hit'])
            for r in group:
                case = int(r['case'])
                suite = 'old_terrain' if case==6082 else 'local_terrain'
                ref = self.episodes[suite,case,mode if mode in ('before','after') else 'before']
                self.assertEqual((r['start'],r['speed']),(ref['start'],ref['speed']))
                if mode in ('before','after'):
                    self.assertEqual(r['hit'],ref[HIT])
                    self.assertEqual(r['dx_mm'],ref['rear2_dx180_mm'])
                    self.assertEqual(r['rear2_jz_ns'],ref['rear2_accumulated_ns'])


if __name__=='__main__':
    unittest.main()
