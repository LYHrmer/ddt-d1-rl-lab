"""Compare the four live captures with the archived policies and results."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from . import tempo_replay as replay
from .step_env import R
from .stride_replay import schedule


def read(path):
    return json.loads((replay.HERE/'results'/path).read_bytes())


class TempoReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = read('tempo/replay/metrics.json')
        cls.mac = replay.paired(replay.Encoder(),'mac',*replay.native())

    def check_scene(self, scene):
        key = scene['key']
        record = self.metrics['cases'][key]
        for k in ('seed','platform','focus','front','events','shots','evidence'):
            self.assertEqual(scene[k],record[k])
        self.assertEqual([list(x) for x in scene['clock']],record['clock'])
        self.assertEqual(scene['shots']['failure'],scene['clips'][1]['report']['ticks'])
        self.assertEqual(scene['evidence']['failure']['old'],scene['clips'][1]['rows'][-1])
        self.assertEqual(scene['shots']['switch'],scene['clock'][2][0])
        for clip, arm in zip(scene['clips'], ('current','previous'), strict=True):
            report = clip['report']
            self.assertEqual(report, record[arm])
            self.assertEqual(len(clip['rows']), report['ticks']+1)
            for k in ('load','lift','wheel','hub','ahead','assist'):
                a = np.array([r[k] for r in clip['rows']])
                self.assertEqual(a.shape[1],2 if k=='assist' else 4)
                self.assertTrue(np.isfinite(a).all())
            for axle, j in [('front',scene['front']),('rear',scene['front']+2)]:
                timing = report['approach'][axle]
                i = timing['cross_tick']
                self.assertEqual(i is not None,timing['crossed'])
                if i is not None:
                    self.assertLessEqual(clip['rows'][i]['ahead'][j],0.)
                    self.assertGreater(clip['rows'][i-1]['ahead'][j],0.)
                    self.assertEqual(clip['rows'][i]['hub'][j],timing['cross_hub_mm'])
                if timing['first_tick'] is not None:
                    row = clip['rows'][timing['first_tick']]
                    self.assertGreater(row['hub'][j],10.)
                    self.assertGreater(row['lift'][j],.05)
                    self.assertAlmostEqual(row['load'][j],timing['first_load_n'])
                    self.assertAlmostEqual(row['ahead'][j],timing['distance_mm'])
                if timing['unloaded_tick'] is not None:
                    self.assertLessEqual(clip['rows'][timing['unloaded_tick']]['load'][j],20.)
            window = report['handoff']
            self.assertAlmostEqual(window['stop_s']-window['start_s'],.8)
            self.assertTrue(0 <= window['front_share'] <= 1.)
            self.assertLessEqual(window['both_loaded_ms']+window['rear_unloaded_ms'],800)
        frames, delays = schedule(int(key=='web'),scene)
        self.assertEqual(frames[-1][0]['tick'],scene['ticks'])
        self.assertEqual(len(frames),len(delays))
        self.assertTrue(all(d>0 and d%10==0 for d in delays))
        self.assertTrue(set(scene['shots'].values()).issubset(f[0]['tick'] for f in frames))

    def test_native_clocks_and_contact(self):
        self.assertEqual(self.mac['shots']['failure'],484)
        self.assertEqual(self.mac['front'],0)
        self.assertEqual([t for t,_ in self.mac['clock']], [138,313,442,608,790,1015,1305])
        hit = self.mac['clips'][1]['report']['interference']
        self.assertEqual((hit['piece'],hit['body']), ('rock_5','FL_calf'))
        self.assertAlmostEqual(hit['distance_mm'], .841207, places=4)
        self.assertTrue(np.isfinite(hit['position']).all())
        self.check_scene(self.mac)

    def test_matching_platform_reports(self):
        for key, filename, seed in [('mac','audit',50123), ('web','web',48131)]:
            case = self.metrics['cases'][key]
            a,b = case['current'], case['previous']
            self.assertEqual(a['audit']['seed'],seed)
            self.assertEqual(a['audit']['layout'],b['audit']['layout'])
            self.assertEqual(a['audit']['switches'],b['audit']['switches'])
            self.assertEqual(b['audit']['terminal'],'fallen' if key=='mac' else 'stall')
            self.assertTrue(a['audit']['stable'])
            for report in (a,b):
                for axle, j in [('front', case['front']), ('rear', case['front']+2)]:
                    timing = report['approach'][axle]
                    event = next(e for e in report['audit']['events'] if e['piece']==case['focus'] and e['leg']==j)
                    self.assertEqual(event['early'],timing['early'])
                    if timing['early']:
                        self.assertGreater(timing['distance_mm'],R*1000.)
            groups = read('tempo/'+filename+'.json')['groups']
            self.assertTrue(any(c['new']==a['audit'] and c['old']==b['audit']
                                for g in groups.values() for c in g['cases']))
            archive = read('stride/'+filename+'.json')['groups']
            self.assertTrue(any(c['new']==b['audit'] for g in archive.values() for c in g['cases']))

    @unittest.skipUnless(os.environ.get('D1_TEMPO_SITE'),'Set D1_TEMPO_SITE to test the WASM capture')
    def test_wasm_clocks_and_stall(self):
        site = Path(os.environ['D1_TEMPO_SITE'])
        for name, checksum in replay.hashes(site).items():
            self.assertEqual(checksum,self.metrics[name])
        web = replay.paired(replay.Encoder(),'web',*replay.browser(site))
        self.assertEqual(web['front'],1)
        self.assertEqual(web['shots']['failure'],637)
        self.assertEqual(web['shots']['window'],512)
        self.assertEqual(web['clock'][:4],[(150,.68),(300,.52),(450,.68),(600,.52)])
        self.assertLess(web['clips'][1]['report']['advance_2_5_m'],.04)
        self.check_scene(web)
