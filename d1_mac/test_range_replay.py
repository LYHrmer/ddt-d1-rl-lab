"""Verify the six paired Range replays using audit records and fresh traces."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from . import range_replay as replay


def read(path):
    return json.loads((replay.HERE/'results/range'/path).read_bytes())


class RangeReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = read('replay/metrics.json')

    def check_scene(self, key, traces):
        scene = replay.paired(replay.Encoder(),key,*traces)
        record = self.metrics['cases'][key]
        for field in ('seed','platform','focus','front','events','shots','evidence'):
            self.assertEqual(scene[field],record[field])
        self.assertEqual([list(x) for x in scene['clock']],record['clock'])
        for clip,arm,tag in zip(scene['clips'],('current','previous'),('new','old'),strict=True):
            report,rows = clip['report'],clip['rows']
            self.assertEqual(report,record[arm])
            self.assertEqual(len(rows),report['ticks']+1)
            for label,t in scene['shots'].items():
                # Freeze the final pose in 3D, but never invent a later observation.
                self.assertEqual(record['evidence'][label][tag],rows[t] if t<len(rows) else None)
            for field in ('lift','load','hub','ahead','wheel'):
                v = np.array([r[field] for r in rows])
                self.assertEqual(v.shape,(len(rows),4))
                self.assertTrue(np.isfinite(v).all())
            for axle,j in [('front',scene['front']),('rear',scene['front']+2)]:
                timing = report['approach'][axle]
                i = timing['cross_tick']
                self.assertEqual(i is not None,timing['crossed'])
                if i is not None:
                    self.assertLessEqual(rows[i]['ahead'][j],0.)
                    self.assertGreater(rows[i-1]['ahead'][j],0.)
                    self.assertEqual(rows[i]['hub'][j],timing['cross_hub_mm'])
                    self.assertEqual(rows[i]['load'][j],timing['cross_load_n'])
                if timing['first_tick'] is not None:
                    row = rows[timing['first_tick']]
                    self.assertGreater(row['hub'][j],10.)
                    self.assertGreater(row['lift'][j],.05)
                    self.assertEqual(row['ahead'][j],timing['distance_mm'])
            begin,end = replay.WINDOWS[key]
            window = report['handoff']
            loads = np.array([r['load'] for r in rows[begin:end]])
            self.assertAlmostEqual(window['progress_m'],rows[end]['x']-rows[begin]['x'])
            self.assertEqual(window['per_wheel_unloaded_ms'],(np.sum(loads<=20.,axis=0)*20).tolist())
            loaded = (loads[:,:2].sum(axis=1)>20.) & (loads[:,2:].sum(axis=1)>20.)
            self.assertEqual(window['both_loaded_ms'],loaded.sum()*20)
            for name,stats in report['attitude'].items():
                values = np.abs([r[name] for r in rows])
                self.assertEqual(stats['tick'],np.argmax(values))
                self.assertEqual(stats['outside_ms'],20*sum(values[:-1]>=stats['limit']))
                self.assertAlmostEqual(stats['peak'],rows[stats['tick']][name])
            self.assertAlmostEqual(report['pitch_margin_deg'],12.-max(abs(r['pitch']) for r in rows))
        frames,delays = replay.schedule(list(replay.CASES).index(key),scene)
        stamps = [f[0]['tick'] for f in frames]
        self.assertEqual(stamps,sorted(set(stamps)))
        self.assertEqual((stamps[0],stamps[-1]),(0,scene['ticks']))
        self.assertEqual(len(frames),len(delays))
        self.assertTrue(all(d>0 and d%10==0 for d in delays))
        self.assertTrue(set(scene['shots'].values()).issubset(stamps))

    def test_native_traces(self):
        for key in ('mac58','mac62'):
            with self.subTest(key=key):
                self.check_scene(key,replay.native(key))

    def test_matching_platform_reports(self):
        self.assertEqual(set(self.metrics['cases']),set(replay.CASES))
        native = read('audit.json')['groups']
        wasm = read('web.json')['groups']
        for key,case in self.metrics['cases'].items():
            with self.subTest(key=key):
                a,b = case['current'],case['previous']
                self.assertEqual(b['audit'],replay.historical(key))
                self.assertEqual(a['audit']['layout'],b['audit']['layout'])
                self.assertEqual(b['audit']['stable'],key=='pitch24')
                self.assertEqual(b['audit']['terminal'],{'pitch24':'finish','mac58':'fallen'}.get(key,'stall'))
                self.assertTrue(a['audit']['stable'])
                self.assertGreater(a['pitch_margin_deg'],b['pitch_margin_deg'])
                self.assertGreaterEqual(a['audit']['early'],b['audit']['early'])
                self.assertEqual(a['audit']['targets'],b['audit']['targets'])
                if key.startswith('mac'):
                    trials = native['approach']['cases']
                    self.assertLess(a['handoff']['rear_unloaded_ms'],b['handoff']['rear_unloaded_ms'])
                else:
                    trials = wasm['variable' if key=='pitch24' else 'shifted']['cases']
                    if key.startswith('split'):
                        self.assertFalse(b['approach']['rear']['crossed'])
                        self.assertTrue(a['approach']['rear']['crossed'])
                self.assertTrue(any(c['new']==a['audit'] and c['old']==b['audit'] for c in trials))
                for report in (a,b):
                    trial = report['audit']
                    self.assertEqual((trial['name'],trial['seed'],trial['speed']),replay.CASES[key])
                    self.assertEqual(trial.get('switches',[]),[list(s) for s in replay.SCHEDULES[key]])
                    self.assertAlmostEqual(report['pitch_margin_deg'],12.-trial['pitch_deg'])
                    for axle,j in [('front',case['front']),('rear',case['front']+2)]:
                        timing = report['approach'][axle]
                        event = next(e for e in trial['events'] if e['piece']==case['focus'] and e['leg']==j)
                        self.assertEqual(event['early'],timing['early'])
                        self.assertEqual(event['crossed'],timing['crossed'])

    def test_support_failure_markers(self):
        for key,tick in dict(mac58=1424,mac62=937,split22=651,split23=650,cross23=891,pitch24=492).items():
            case = self.metrics['cases'][key]
            self.assertEqual(case['shots']['failure'],tick)
            self.assertEqual(case['evidence']['failure']['time_s'],tick*20/1000)
            if key.startswith('mac'):
                self.assertEqual(case['clock'],[])
            elif key=='pitch24':
                self.assertEqual(case['clock'][:4],[[122,.53],[289,.66],[459,.53],[586,.66]])
                self.assertEqual(case['previous']['attitude']['pitch']['tick'],tick)
                self.assertAlmostEqual(case['previous']['pitch_margin_deg'],.24,places=2)
            else:
                lo,hi = (.65,.54) if key=='cross23' else (.54,.65)
                self.assertEqual(case['clock'][:4],[[131,lo],[295,hi],[452,lo],[596,hi]])
                self.assertLess(case['previous']['advance_2_5_m'],.04)

    @unittest.skipUnless(os.environ.get('D1_RANGE_SITE'),'Set D1_RANGE_SITE to recapture WASM')
    def test_wasm_traces(self):
        site = Path(os.environ['D1_RANGE_SITE'])
        for name,checksum in replay.hashes(site).items():
            self.assertEqual(checksum,self.metrics[name])
        for key in ('split22','split23','cross23','pitch24'):
            with self.subTest(key=key):
                self.check_scene(key,replay.browser(site,key))
