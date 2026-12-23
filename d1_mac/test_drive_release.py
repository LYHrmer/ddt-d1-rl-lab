"""Cross-check the published experiments against weights, controls and held-out cases."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from .drive_audit import cases, representative, MEASURES
from .balance_diagnose import grid
from .drive_diagnose import exact580, summarize as summarize_diagnosis
from .drive_train import BASELINE, initial
from .drive_stall import approaches, PROBES
from .d435_run import drive_approaches
from .drive_select import known, trims, development, failures, ranked, summarize, low_cost
from .d435_run import digest

ROOT = Path(__file__).parent/'results/drive'


def table(file):
    with (ROOT/file).open(newline='') as f:
        return list(csv.DictReader(f))


def info(file):
    return json.loads((ROOT/file).read_text())


def spec(row):
    return int(row['seed']),float(row['speed']),float(row['x'])


class DriveReleaseTests(unittest.TestCase):
    def test_single_frozen_controller(self):
        cfg = info('selection.json')
        actual = digest(ROOT/'drive.npz')
        self.assertEqual(cfg['sha256'],actual)
        self.assertEqual(cfg['hashes'][cfg['selected']],actual)
        for stage in ('pilot','screen','final'):
            self.assertEqual(cfg[stage]['ranked'],ranked(cfg[stage]['scores']))
        self.assertEqual(cfg['final']['ranked'][0],cfg['selected'])
        self.assertEqual(cfg['baseline_sha256'],digest(BASELINE))
        with np.load(ROOT/'train/initial.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(f['advance'],initial())
        with np.load(ROOT/'train'/(cfg['parent']+'.npz'),allow_pickle=False) as f:
            candidates = dict(trims(f['advance']))
        for name,sha in cfg['hashes'].items():
            path = ROOT/('train' if name.startswith('policy-') else 'candidates')/(name+'.npz')
            self.assertEqual(digest(path),sha)
            if name in candidates:
                with np.load(path,allow_pickle=False) as f:
                    np.testing.assert_array_equal(candidates[name],f['advance'])
        for path in ('demo.json','summary.json','regression/summary.json','load.json','diagnose5180.json','speed.json'):
            report = info(path)
            self.assertEqual(report['before_sha256'],digest(BASELINE))
            self.assertEqual(report['after_sha256'],actual)

    def test_training_and_selection_disjoint_from_new_tests(self):
        rows = table('train/sampled.csv')
        cfg = info('train/training.json')
        self.assertEqual(len(rows),cfg['episodes'])
        self.assertEqual(len(rows),64*32)
        self.assertEqual(cfg['baseline_sha256'],digest(BASELINE))
        self.assertEqual(sum(r['source']!='0' for r in rows),cfg['retries'])
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertEqual((a['sign'],b['sign']),('1','-1'))
            self.assertEqual(spec(a),spec(b))
        test = {(seed,v,x) for _,(_,v,_,seed,x) in cases()}
        test.update((p,v,x) for _,p,v,x in exact580())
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
                    for k in ('active_traverse_within_10pct','active_traverse_within_5pct','rear23_free','active_pass'):
                        self.assertEqual(sum(int(r[m+'_'+k]) for r in group),summary[k])
                    for k in ('max_pitch_deg','speed_std_mps','front_upward_impulse_ns','rear_upward_impulse_ns','traverse_mps',*MEASURES):
                        vals = [float(r[m+'_'+k]) for r in group if r[m+'_'+k]]
                        self.assertEqual(len(vals),summary[k]['valid'])
                        self.assertAlmostEqual(float(np.mean(vals)),summary[k]['mean'])

    def test_replay_uses_median_pairs_and_actual_poses(self):
        demo = info('demo.json')
        self.assertEqual(demo['drive'],info('cases.json'))
        pairs = [{k:v if k in ('source','split') else json.loads(v) if v else None
                  for k,v in raw.items()} for raw in table('pairs.csv')]
        episodes = {(r['case'],r['mode']):r for r in table('episodes.csv')}
        for row in table('regression/episodes.csv'):
            if row['case']=='5180':
                episodes[row['case'],row['mode']] = row
        for band,case in demo['drive'].items():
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

    def test_low_speed_calibration_reproduces_selection(self):
        report = info('selection.json')
        dev = table('development.csv')
        rows = {}
        for r in dev:
            if r['stage']!='screen' or r['band']!='low':
                continue
            for k in list(r):
                if k not in ('name','stage','band','missed'):
                    r[k] = json.loads(r[k]) if r[k] else None
            rows.setdefault(r['name'],[]).append(r)
        for name,expected in report['pilot']['scores'].items():
            initial_screen = rows[name][:report['pilot']['count']]
            self.assertEqual(len(initial_screen),12)
            score = summarize(initial_screen)
            self.assertEqual(score['gate'],expected['gate'])
            self.assertAlmostEqual(low_cost(score['bands']['low']),expected['cost'])
        leaders = set(report['pilot']['ranked'][:7])
        self.assertEqual(leaders,{n for n in report['screen']['scores'] if n.startswith('trim-')})

    def test_neighborhood_and_replay(self):
        report = info('diagnose5180.json')
        for name,grid_spec in (('near5180',grid()),('exact580',exact580())):
            rows = table(name+'.csv')
            expected = [s[1:] for s in grid_spec]
            for mode in ('before','after'):
                self.assertEqual([spec(r) for r in rows if r['mode']==mode],expected)
            parsed = [{k:v if k in ('mode','missed') else json.loads(v) if v else None
                       for k,v in r.items()} for r in rows]
            self.assertEqual(summarize_diagnosis(parsed),report[name])
        demo = info('demo.json')
        for mode in ('before','after'):
            record = report['original'][mode]
            trace = [r for r in table('trace5180.csv') if r['mode']==mode]
            self.assertEqual([int(r['time_ms']) for r in trace],list(range(4350,5401,2)))
            progress = next(r for r in table('regression/progress.csv')
                            if r['mode']==mode and r['case']=='5180')
            replay = demo['scenes']['mid'][mode]['result']
            for k in ('rear2_dx180_mm','rear2_wheel_dx180_mm'):
                self.assertAlmostEqual(replay[k],float(progress[k]))
            self.assertAlmostEqual(replay['front3_jx_ns'],record['front3_jx_ns'])
            self.assertAlmostEqual(replay['traverse_mps'],record['actual'])
            self.assertAlmostEqual(record['dx2'],sum(2*float(r['vx_mps']) for r in trace
                                                       if int(r['in_dx180'])))

    def test_speed_duration_and_overshoot(self):
        rows = table('speed.csv')
        self.assertEqual(len(rows),242)
        self.assertEqual(len({(r['case'],r['mode']) for r in rows}),242)
        probe = info('diagnose5180.json')['original']
        for r in rows:
            self.assertAlmostEqual(sum(float(r[k]) for k in ('over_pct','under_pct','in_band_pct')),100.)
            self.assertGreaterEqual(float(r['near_stop_ms']),float(r['reverse_ms']))
            self.assertAlmostEqual(float(r['excess_m']),float(r['excess_mps'])*float(r['traverse_s']))
            if r['case']=='5180':
                self.assertAlmostEqual(float(r['traverse_mps']),probe[r['mode']]['actual'])

    def test_post_freeze_stall_probes(self):
        rows = table('stall.csv')
        expected = list(approaches())
        self.assertEqual(len(expected),125)
        for case in PROBES:
            manifest = info(f'case{case}.json')
            self.assertEqual(manifest['mid']['case'],case)
            drive_approaches(manifest)
        demo = info('stall_demo.json')
        self.assertEqual(demo['drive'],info('case5453.json'))
        history = {(int(r['case']),r['mode']):r for r in table('regression/episodes.csv')
                   if int(r['case']) in PROBES}
        for m in ('before','after'):
            group = [r for r in rows if r['mode']==m]
            self.assertEqual([spec(r) for r in group],[a[1:] for _,a in expected])
            for row,(case,_) in zip(group,expected):
                self.assertEqual(row['case'],str(case) if case else '')
                if row['suite']=='original':
                    self.assertEqual(row['active'],history[case,m]['active_pass'])
                    self.assertEqual(row['actual'],history[case,m]['traverse_mps'])
            original = history[5453,m]
            clip = demo['scenes']['mid'][m]
            self.assertEqual(clip['result']['active_pass'],int(original['active_pass']))
            self.assertAlmostEqual(clip['result']['max_pitch_deg'],float(original['max_pitch_deg']))
            self.assertEqual(clip['risers'][1]['rear_edge_ms'] is None, m=='after')
            self.assertEqual(sum(int(r['hit']) for r in group if r['suite']=='regular'),75)
            for case in PROBES:
                local = [r for r in group if r['case']==str(case)]
                self.assertEqual(len(local),25)
                self.assertEqual(sum(int(r['hit']) for r in local),25 if m=='before' else 21)

    def test_full_axle_loads(self):
        rows = table('load.csv')
        self.assertEqual(len(rows),240)
        for r in rows:
            f,b = [float(r[a+'_load_ns']) for a in ('front','rear')]
            self.assertAlmostEqual(f+b,float(r['total_load_ns']))
            self.assertAlmostEqual(100*f/(f+b),float(r['front_pct']))
            self.assertAlmostEqual(abs(f-b),float(r['gap_ns']))
            self.assertGreaterEqual(float(r['instant_gap_ns'])+1.e-8,abs(f-b))


if __name__=='__main__':
    unittest.main()
