"""Check the frozen policy, paired tests, physical metrics and both replay clips."""
import csv
import json
import math
from pathlib import Path
import unittest

import numpy as np

from .d435_run import digest
from .smooth_audit import BASELINE,cases,representative
from .smooth_diagnose import neighborhood
from .smooth_select import BANDS,development,failures,ranked

ROOT = Path(__file__).parent/'results/smooth'


def data(name):
    return json.loads((ROOT/name).read_text())


def table(name):
    with (ROOT/name).open(newline='') as f:
        return list(csv.DictReader(f))


def spec(r):
    return r['band'],int(r['seed']),float(r['speed']),float(r['x'])


class SmoothRelease(unittest.TestCase):
    def test_same_frozen_controller(self):
        model = digest(ROOT/'smooth.npz')
        report = data('selection.json')
        self.assertEqual(report['sha256'],model)
        self.assertEqual(report['baseline_sha256'],digest(BASELINE))
        final = report['final']
        self.assertEqual(final['ranked'],ranked(final['scores']))
        self.assertEqual(report['selected'],final['ranked'][0])
        self.assertEqual(model,report['hashes'][report['selected']])
        for k,sha in report['hashes'].items():
            folder = 'train' if k.startswith('policy-') or k=='initial' else 'candidates'
            self.assertEqual(sha,digest(ROOT/folder/(k+'.npz')))
        for name in ('summary.json','regression/summary.json','demo.json'):
            self.assertEqual(data(name)['before_sha256'],digest(BASELINE))
            self.assertEqual(data(name)['after_sha256'],model)

    def test_training_sampling_and_selection(self):
        rows = table('train/sampled.csv')
        self.assertEqual(len(rows),2560)
        info = data('train/training.json')
        self.assertEqual(info['baseline_sha256'],digest(BASELINE))
        self.assertEqual(info['episodes'],len(rows))
        for b,n in zip(BANDS,[1040,560,960]):
            self.assertEqual(sum(r['band']==b for r in rows),n)
        test = {(b,p,v,x) for _,(b,v,_,p,x) in cases()}
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertEqual(spec(a),spec(b))
            self.assertNotIn(spec(a),test)
            self.assertEqual((a['sign'],b['sign']),('1','-1'))
            if int(a['source']):
                old = rows[int(a['source'])-1]
                self.assertEqual(a['band'],old['band'])
                self.assertLess(int(old['update']),int(a['update']))
        retry = set(failures(ROOT))
        selected = data('selection.json')
        dev = table('development.csv')
        pool = set(development())|set(development(True))|retry
        self.assertEqual(len(retry),selected['final']['retries'])
        self.assertFalse(pool & test)
        self.assertTrue(all(spec(r) in pool for r in dev))
        for name in selected['final']['ranked']:
            group = [r for r in dev if r['name']==name]
            self.assertEqual({spec(r) for r in group},pool)
            self.assertEqual(len(group),len(pool))

    def test_all_pairs_support_clearance_and_velocity(self):
        prior = BASELINE.parents[1]
        old = {}
        for sub in ('','regression/'):
            with (prior/(sub+'episodes.csv')).open() as f:
                old.update({r['case']:r for r in csv.DictReader(f) if r['mode']=='after'})
        for sub,reg in (('',False),('regression/',True)):
            stats = data(sub+'summary.json')
            rows = table(sub+'pairs.csv')
            suite = dict(cases(reg))
            self.assertEqual(len(rows),len(suite))
            self.assertEqual({int(r['case']) for r in rows},set(suite))
            for r in rows:
                self.assertEqual((r['source'],float(r['speed']),float(r['offset']),
                                  int(r['seed']),float(r['start'])),suite[int(r['case'])])
                if reg:
                    for key in ('traverse_mps','total_impulse_ns','max_pitch_deg','upward_impulse_ns'):
                        self.assertEqual(float(r['before_'+key]),float(old[r['case']][key]))
                for m in ('before_','after_'):
                    if r[m+'speed_std_mps']:
                        offset = float(r[m+'traverse_mps'])-float(r['speed'])
                        self.assertAlmostEqual(float(r[m+'speed_std_mps'])**2+offset**2,
                                               float(r[m+'traverse_rmse_mps'])**2)
                    if r[m+'rear23_upward_impulse_ns']:
                        self.assertAlmostEqual(float(r[m+'rear23_upward_impulse_ns']),
                            sum(float(r[m+f'rear{i}_upward_impulse_ns']) for i in (2,3)))
                        self.assertEqual(float(r[m+'rear23_min_edge_mm']),
                                         min(float(r[m+f'rear{i}_edge_mm']) for i in (2,3)))
            for b in ('all',*BANDS):
                g = [r for r in rows if b=='all' or r['split']==b]
                for m in ('before','after'):
                    s = stats[b][m]
                    for k in ('active_pass','within','active_traverse_within_10pct','rear23_free'):
                        self.assertEqual(sum(int(r[m+'_'+k]) for r in g),s[k])
                    for k in ('max_pitch_deg','speed_std_mps','rear23_upward_impulse_ns','rear2_edge_mm','rear3_edge_mm'):
                        values = [float(r[m+'_'+k]) for r in g if r[m+'_'+k]]
                        self.assertEqual(len(values),s[k]['valid'])
                        self.assertAlmostEqual(float(np.mean(values)),s[k]['mean'])

    def test_local_recheck_includes_failed_approach(self):
        attempts = table('regression/neighborhood.csv')
        grid = list(neighborhood())
        self.assertEqual(len(set(grid)), 25)
        self.assertEqual(len(attempts), 4 * len(grid))
        failure, = table('regression/failures.csv')
        self.assertEqual(failure['case'], '3353')
        self.assertEqual(grid[0], (failure['split'], int(failure['seed']),
                                   float(failure['speed']), float(failure['start'])))
        counts = {'split': (25, 25), 'smooth': (21, 20),
                  'policy-056': (23, 22), 'policy-064': (23, 22)}
        for name, expected in counts.items():
            rows = [r for r in attempts if r['name'] == name]
            self.assertEqual(list(map(spec, rows)), grid)
            self.assertTrue(all(r['stage'] == 'debug' for r in rows))
            self.assertEqual(tuple(sum(int(r[k]) for r in rows)
                                   for k in ('active', 'hit')), expected)
            self.assertEqual(rows[0]['hit'] == '1', name == 'split')

    def test_representative_replay(self):
        demo = data('demo.json')
        self.assertEqual(demo['smooth'],data('cases.json'))
        eps = {(r['case'],r['mode']):r for r in table('episodes.csv')}
        risers = {(r['case'],r['mode'],int(r['step'])):r for r in table('risers.csv')}
        pairs = []
        for raw in table('pairs.csv'):
            pairs.append({k:(v if k in ('source','split') else json.loads(v) if v else None)
                          for k,v in raw.items()})
        for band,s in demo['smooth'].items():
            self.assertEqual(s,representative(pairs,band))
            for mode in ('before','after'):
                clip = demo['scenes'][band][mode]
                self.assertEqual(clip['verified_pixels'],clip['exposures']*1080)
                self.assertEqual(len(clip['risers']),4)
                key = str(s['case']),mode
                for k in ('max_pitch_deg','speed_std_mps','traverse_mps','active_pass','rear23_upward_impulse_ns'):
                    self.assertAlmostEqual(clip['result'][k],float(eps[key][k]))
                for step in clip['risers']:
                    ref = risers[key+(step['step'],)]
                    for k,v in step.items():
                        if v is None:
                            self.assertEqual(ref[k],'')
                        else:
                            self.assertTrue(math.isclose(v,float(ref[k]),abs_tol=1.e-9))


if __name__=='__main__':
    unittest.main()
