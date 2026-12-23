"""Cross-check the published experiments against weights, controls and held-out cases."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from .balance_audit import cases, representative, MEASURES
from .balance_diagnose import grid
from .advance_diagnose import fixed_speed
from .balance_train import BASELINE, initial
from .balance_select import known, calibration, development, failures, ranked, summarize
from .d435_run import digest
from .smooth_diagnose import neighborhood

ROOT = Path(__file__).parent/'results/balance'


def table(file):
    with (ROOT/file).open(newline='') as f:
        return list(csv.DictReader(f))


def info(file):
    return json.loads((ROOT/file).read_text())


def spec(row):
    return int(row['seed']),float(row['speed']),float(row['x'])


class BalanceReleaseTests(unittest.TestCase):
    def test_single_frozen_controller(self):
        cfg = info('selection.json')
        actual = digest(ROOT/'balance.npz')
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
        for path in ('demo.json','summary.json','regression/summary.json','load.json'):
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
        allowed = set(development())|set(development(True))|set(failures(ROOT))|set(known())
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
                    for k in ('max_pitch_deg','speed_std_mps','front_upward_impulse_ns','rear_upward_impulse_ns','traverse_mps',*MEASURES):
                        vals = [float(r[m+'_'+k]) for r in group if r[m+'_'+k]]
                        self.assertEqual(len(vals),summary[k]['valid'])
                        self.assertAlmostEqual(float(np.mean(vals)),summary[k]['mean'])

    def test_replay_uses_median_pairs_and_actual_poses(self):
        demo = info('demo.json')
        self.assertEqual(demo['balance'],info('cases.json'))
        pairs = [{k:v if k in ('source','split') else json.loads(v) if v else None
                  for k,v in raw.items()} for raw in table('pairs.csv')]
        episodes = {(r['case'],r['mode']):r for r in table('episodes.csv')}
        for band,case in demo['balance'].items():
            self.assertEqual(case,representative(pairs,band))
            for mode in ('before','after'):
                clip = demo['scenes'][band][mode]
                row = episodes[str(case['case']),mode]
                self.assertEqual(clip['exposures']*1080,clip['verified_pixels'])
                self.assertEqual(len(clip['risers']),4)
                for k in ('max_pitch_deg','speed_std_mps','speed_span_mps','traverse_mps',
                          'active_pass','front_upward_impulse_ns','rear_upward_impulse_ns'):
                    self.assertAlmostEqual(clip['result'][k],float(row[k]))
                for a in ('front','rear'):
                    self.assertAlmostEqual(sum(r[a+'_upward_impulse_ns'] for r in clip['risers']),
                                           float(row[a+'_upward_impulse_ns']))

    def test_slowdown_matches_original_case_and_physics(self):
        demo = info('slowdown_demo.json')
        self.assertEqual(demo['balance'],info('slowdown.json'))
        case = demo['balance']['mid']
        self.assertEqual(case['case'],5180)
        self.assertEqual((case['seed'],case['speed'],case['x']),next(grid())[1:])
        pairs = next(r for r in table('pairs.csv') if r['case']=='5180')
        for mode in ('before','after'):
            rows = [r for r in table('near5180.csv') if r['mode']==mode]
            self.assertEqual([spec(r) for r in rows],[s[1:] for s in grid()])
            self.assertEqual(sum(int(r['hit']) for r in rows),25 if mode=='before' else 22)
            result = demo['scenes']['mid'][mode]['result']
            for k in ('traverse_mps','speed_std_mps','active_pass','max_pitch_deg'):
                self.assertAlmostEqual(result[k],float(pairs[mode+'_'+k]))
            self.assertAlmostEqual(result['traverse_mps'],float(rows[0]['actual']))
            trace = [r for r in table('trace5180.csv') if r['mode']==mode]
            self.assertEqual([int(r['time_ms']) for r in trace],list(range(4350,5401,2)))
            dx = sum(2*float(r['vx_mps']) for r in trace if int(r['in_dx180']))
            self.assertAlmostEqual(dx,float(rows[0]['dx2']))

    def test_axle_loads_and_previous_stall(self):
        for file,grid in (('neighborhood.csv',neighborhood()),('exact.csv',fixed_speed())):
            wanted = [(p,v,x) for _,p,v,x in grid]
            for m in ('before','after'):
                self.assertEqual([spec(r) for r in table(file) if r['mode']==m],wanted)
        for m in ('before','after'):
            known = next(r for r in table('neighborhood.csv') if r['mode']==m)
            progress = next(r for r in table('regression/progress.csv') if r['mode']==m)
            self.assertEqual(progress['case'],'3353')
            self.assertAlmostEqual(float(known['dx2']),float(progress['rear2_dx180_mm']))
        loads = table('load.csv')
        self.assertEqual(len(loads),240)
        for row in loads:
            f,b = [float(row[a+'_load_ns']) for a in ('front','rear')]
            self.assertAlmostEqual(f+b,float(row['total_load_ns']))
            self.assertAlmostEqual(100*f/(f+b),float(row['front_pct']))
            self.assertAlmostEqual(abs(f-b),float(row['gap_ns']))
            self.assertGreaterEqual(float(row['instant_gap_ns'])+1.e-8,abs(f-b))


if __name__=='__main__':
    unittest.main()
