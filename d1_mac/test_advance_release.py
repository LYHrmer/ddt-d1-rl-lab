"""Cross-check the published experiments against weights, controls and held-out cases."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from .advance_audit import cases, DISTANCES
from .advance_diagnose import fixed_speed
from .advance_policy import BASELINE, initial
from .advance_select import calibration, development, failures, ranked, summarize
from .d435_run import digest
from .smooth_diagnose import neighborhood

ROOT = Path(__file__).parent/'results/advance'


def table(file):
    with (ROOT/file).open(newline='') as f:
        return list(csv.DictReader(f))


def info(file):
    return json.loads((ROOT/file).read_text())


def spec(row):
    return int(row['seed']),float(row['speed']),float(row['x'])


class AdvanceReleaseTests(unittest.TestCase):
    def test_single_frozen_controller(self):
        cfg = info('selection.json')
        actual = digest(ROOT/'advance.npz')
        self.assertEqual(cfg['sha256'],actual)
        self.assertEqual(cfg['hashes'][cfg['selected']],actual)
        for stage in ('screen','final'):
            self.assertEqual(cfg[stage]['ranked'],ranked(cfg[stage]['scores']))
        self.assertEqual(cfg['final']['ranked'][0],cfg['selected'])
        self.assertEqual(cfg['baseline_sha256'],digest(BASELINE))
        with np.load(ROOT/'train/initial.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(f['advance'],initial())
        with np.load(ROOT/'train'/(cfg['parent']+'.npz'),allow_pickle=False) as f:
            candidates = dict(calibration(f['advance']))
        for name,sha in cfg['hashes'].items():
            path = ROOT/('train' if name.startswith('policy-') else 'candidates')/(name+'.npz')
            self.assertEqual(digest(path),sha)
            if name in candidates:
                with np.load(path,allow_pickle=False) as f:
                    np.testing.assert_array_equal(candidates[name],f['advance'])
        for path in ('demo.json','summary.json','regression/summary.json'):
            report = info(path)
            self.assertEqual(report['before_sha256'],digest(BASELINE))
            self.assertEqual(report['after_sha256'],actual)

    def test_training_and_selection_disjoint_from_new_tests(self):
        rows = table('train/sampled.csv')
        cfg = info('train/training.json')
        self.assertEqual(len(rows),cfg['episodes'])
        self.assertEqual(len(rows),56*32)
        self.assertEqual(cfg['baseline_sha256'],digest(BASELINE))
        self.assertEqual(sum(r['source']!='0' for r in rows),cfg['retries'])
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertEqual((a['sign'],b['sign']),('1','-1'))
            self.assertEqual(spec(a),spec(b))
        test = {(seed,v,x) for _,(_,v,_,seed,x) in cases()}
        test.update((p,v,x) for _,p,v,x in fixed_speed())
        self.assertFalse({spec(r) for r in rows} & test)
        dev = table('development.csv')
        self.assertFalse({spec(r) for r in dev} & test)
        allowed = set(development())|set(development(True))|set(failures(ROOT))|{next(neighborhood())}
        final = info('selection.json')['final']
        for name in final['ranked']:
            group = [r for r in dev if r['name']==name]
            self.assertEqual({(r['band'],*spec(r)) for r in group},allowed)
            self.assertEqual(len(group),len(allowed))
            for r in group:
                for k in list(r):
                    if k not in ('name','stage','band','missed'):
                        r[k] = json.loads(r[k]) if r[k] else None
            self.assertEqual(summarize(group),final['scores'][name])

    def test_paired_approaches_and_high_speed_parity(self):
        for sub,history in (('',False),('regression/',True)):
            pairs = table(sub+'pairs.csv')
            expected = dict(cases(history))
            self.assertEqual(len(pairs),len(expected))
            self.assertEqual({int(r['case']) for r in pairs},set(expected))
            report = info(sub+'summary.json')
            for r in pairs:
                self.assertEqual((r['source'],float(r['speed']),float(r['offset']),
                                  int(r['seed']),float(r['start'])),expected[int(r['case'])])
                if r['split']=='fast':
                    for key in r:
                        if key.startswith('before_'):
                            self.assertEqual(r[key],r['after_'+key[7:]])
            for label,*_ in report['bands']:
                group = [r for r in pairs if r['split']==label]
                for m in ('before','after'):
                    summary = report[label][m]
                    for k in ('active_traverse_within_10pct','rear23_free','active_pass'):
                        self.assertEqual(sum(int(r[m+'_'+k]) for r in group),summary[k])
                    for k in ('max_pitch_deg','speed_std_mps','rear_upward_impulse_ns','traverse_mps'):
                        vals = [float(r[m+'_'+k]) for r in group if r[m+'_'+k]]
                        self.assertEqual(len(vals),summary[k]['valid'])
                        self.assertAlmostEqual(float(np.mean(vals)),summary[k]['mean'])

    def test_physics_trace_integral(self):
        trace = table('trace3353.csv')
        grid = table('neighborhood.csv')
        for row in grid[:2]:
            samples = [r for r in trace if r['mode']==row['mode']]
            self.assertEqual([int(r['time_ms']) for r in samples],list(range(4000,4601,2)))
            window = [r for r in samples if r['in_dx180']=='1']
            self.assertEqual(len(window),90)
            self.assertEqual(int(window[0]['time_ms']),int(row['rear2_flex_ms'])+20)
            self.assertAlmostEqual(2.*sum(float(r['vx_mps']) for r in window),float(row['dx2']))
            self.assertAlmostEqual(float(samples[-1]['front3_jx_ns']),float(row['front3_jx_ns']))

    def test_shared_grid_and_replay(self):
        for file,grid in (('neighborhood.csv',neighborhood()),('exact.csv',fixed_speed())):
            wanted = [(p,v,x) for _,p,v,x in grid]
            for m in ('before','after'):
                self.assertEqual([spec(r) for r in table(file) if r['mode']==m],wanted)
        demo = info('demo.json')
        self.assertEqual(demo['advance']['mid']['case'],3353)
        motions = table('regression/progress.csv')
        self.assertEqual(len(motions),2)
        for r in motions:
            self.assertEqual(r['case'],'3353')
            m = r['mode']
            clip = demo['scenes']['mid'][m]
            idx = 0 if m=='before' else 1
            diag = table('neighborhood.csv')[idx]
            for k in DISTANCES:
                self.assertAlmostEqual(clip['result'][k],float(r[k]))
            self.assertAlmostEqual(float(diag['dx2']),float(r['rear2_dx180_mm']))
            self.assertEqual(int(diag['hit']),clip['result']['active_traverse_within_10pct'])
            self.assertEqual(clip['exposures']*1080,clip['verified_pixels'])
            self.assertAlmostEqual(clip['risers'][1]['rear_upward_impulse_ns'],
                                   float(diag['rear2_accumulated_ns']))
            if m=='before':
                self.assertIsNone(clip['result']['traverse_mps'])
                self.assertIsNone(clip['risers'][1]['rear_edge_mm'])


if __name__=='__main__':
    unittest.main()
