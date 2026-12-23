"""Keep the episode table, fitted weights, interventions, traces and viewer in sync."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from .confidence_audit import BASELINE, HIT, SUITES
from .confidence_controls import ARMS, summarize
from .d435_run import digest

ROOT = Path(__file__).parent/'results/confidence'


def read(name):
    return json.loads((ROOT/name).read_text())


def table(name):
    with (ROOT/name).open(newline='') as stream:
        return list(csv.DictReader(stream))


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = read('fit/selection.json')
        cls.calibration = read('fit/calibration.json')
        cls.holdout = read('holdout/summary.json')
        cls.summary = read('audit/summary.json')
        cls.trace = read('trace/trace6350.json')
        cls.controls = read('trace/controls.json')
        cls.demo = read('demo.json')
        cls.rows = {(r['suite'],int(r['case']),r['mode']):r for r in table('audit/episodes.csv')}

    def test_weights_and_paired_training(self):
        sha = digest(ROOT/'fit/final.npz')
        self.assertEqual(self.fit['sha256'],digest(ROOT/'fit'/(self.fit['selected']+'.npz')))
        self.assertEqual(self.fit['sha256'],self.calibration['source_sha256'])
        self.assertEqual(sha,self.calibration['sha256'])
        self.assertEqual(sha,digest(ROOT/'fit'/(self.calibration['selected']+'.npz')))
        for obj in (self.summary,self.holdout,self.demo,self.trace,self.controls):
            self.assertEqual(obj['before_sha256'],digest(BASELINE))
            self.assertEqual(obj['after_sha256'],sha)
        pairs = table('fit/training.csv')
        self.assertEqual(len(pairs),self.fit['episodes'])
        for a,b in zip(pairs[::2],pairs[1::2],strict=True):
            self.assertEqual((a['sign'],b['sign']),('1','-1'))
            for key in ('name','speed','x','seed','scenario','sensor_seed','noise_seed'):
                self.assertEqual(a[key],b[key])

    def test_counts_and_historical_cases(self):
        self.assertEqual(len(self.rows),self.summary['trials']*2)
        for suite in SUITES:
            for mode in ('before','after'):
                group = [r for (s,_,m),r in self.rows.items() if s==suite and m==mode]
                self.assertEqual(len(group),self.summary[suite]['trials'])
                for key in (HIT,'active_pass','stalled','term','active_traverse_within_5pct'):
                    self.assertEqual(sum(int(r[key]) for r in group),self.summary[suite][mode][key])
                self.assertEqual([int(r['case']) for r in group if r['uncrossed_step']=='3'],
                                 self.summary[suite][mode]['uncrossed_third_ids'])

    def test_independent_episodes_and_calibration(self):
        rows = table('holdout/episodes.csv')
        self.assertEqual(len(rows),960)
        self.assertEqual(self.holdout['archive']['reused'],0)
        ids = {int(r['case']) for r in rows}
        self.assertTrue(ids.isdisjoint(set(self.calibration['calibration_ids'])))
        self.assertTrue(ids.isdisjoint(i for _,i,_ in self.rows))
        for suite in self.holdout['scenarios']:
            for mode in ('before','after'):
                group = [r for r in rows if r['suite']==suite and r['mode']==mode]
                self.assertEqual(len(group),96)
                self.assertEqual({int(r['case']) for r in group},ids)
                self.assertEqual(sum(int(r[HIT]) for r in group),self.holdout[suite][mode][HIT])

    def test_trace_is_the_comparison_on_screen(self):
        for mode in ('before','after'):
            result = self.demo['scenes']['local'][mode]['result']
            official = self.rows['prior_combined',6350,mode]
            for key in ('active_pass','park_pass','steps_passed','traverse_mps','dropped_frames'):
                self.assertEqual(result[key],float(official[key]) if official[key] else None)
            for key in ('start_ms','end_ms','front4_jx_ns','rear3_dx180_mm','rear3_edge_mm',
                        'no_target_tread180_ms','front4_tread180_ns','rear3_tread180_ns'):
                self.assertEqual(result[key],self.trace[mode][key])
            samples = [r for r in table('trace/trace6350.csv') if r['mode']==mode]
            np.testing.assert_array_equal(result['target_tread'],
                [[float(r[k+'_tread_n']) for k in ('front4','rear3')] for r in samples])
        lanes = self.demo['scenes']['local']
        self.assertEqual(lanes['before']['result']['dropped_ms'],lanes['after']['result']['dropped_ms'])
        self.assertEqual(len(lanes['after']['result']['decisions']),4)

    def test_interventions_paired(self):
        rows = table('trace/controls.csv')
        self.assertEqual(len(rows),101*len(ARMS))
        self.assertEqual(len({(r['suite'],r['case'],r['mode']) for r in rows}),len(rows))
        for r in rows:
            ref = self.rows[r['suite'],int(r['case']),'after' if r['mode']=='after' else 'before']
            for key in ('speed','start','sensor_seed'):
                self.assertEqual(r[key],ref[key])
            if r['mode'] in ('before','after'):
                self.assertEqual(r['hit'],ref[HIT])
                self.assertEqual(r['uncrossed'],ref['uncrossed_step'])
                self.assertEqual(r['bias'],ref['bias_pct'])
        for suite in ('local_fixed','local_random'):
            numeric = [{k:(v if k in ('suite','mode') else json.loads(v) if v else None)
                        for k,v in r.items()} for r in rows if r['suite']==suite]
            self.assertEqual(summarize(numeric),self.controls[suite])


if __name__=='__main__':
    unittest.main()
