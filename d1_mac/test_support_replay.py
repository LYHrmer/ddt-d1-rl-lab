"""Check all six 3D captures against native and WASM audit records."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from . import support_replay as replay


def read(path):
    return json.loads((replay.HERE/'results'/path).read_bytes())


class SupportReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = read('support/replay/metrics.json')

    def check_scene(self, scene):
        key = scene['key']
        record = self.metrics['cases'][key]
        for k in ('seed','platform','focus','front','events','shots','evidence'):
            self.assertEqual(scene[k],record[k])
        self.assertEqual([list(x) for x in scene['clock']],record['clock'])
        failure = scene['shots']['failure']
        self.assertEqual(scene['evidence']['failure']['old'],scene['clips'][1]['rows'][failure])
        for clip,arm in zip(scene['clips'],('current','previous'),strict=True):
            report,rows = clip['report'],clip['rows']
            self.assertEqual(report,record[arm])
            self.assertEqual(len(rows),report['ticks']+1)
            for k in ('load','lift','wheel','hub','ahead','assist'):
                a = np.array([r[k] for r in rows])
                self.assertEqual(a.shape[1],2 if k=='assist' else 4)
                self.assertTrue(np.isfinite(a).all())
            for axle,j in [('front',scene['front']),('rear',scene['front']+2)]:
                timing = report['approach'][axle]
                i = timing['cross_tick']
                self.assertEqual(i is not None,timing['crossed'])
                if i is not None:
                    self.assertLessEqual(rows[i]['ahead'][j],0.)
                    self.assertGreater(rows[i-1]['ahead'][j],0.)
                    self.assertEqual(rows[i]['hub'][j],timing['cross_hub_mm'])
                if timing['first_tick'] is not None:
                    row = rows[timing['first_tick']]
                    self.assertGreater(row['hub'][j],10.)
                    self.assertGreater(row['lift'][j],.05)
                    self.assertAlmostEqual(row['load'][j],timing['first_load_n'])
                    self.assertAlmostEqual(row['ahead'][j],timing['distance_mm'])
            begin,end = replay.WINDOWS[key]
            window = report['handoff']
            loads = np.array([r['load'] for r in rows[begin:end]])
            self.assertAlmostEqual(window['progress_m'],rows[end]['x']-rows[begin]['x'])
            self.assertEqual(window['per_wheel_unloaded_ms'],(np.sum(loads<=20.,axis=0)*20).tolist())
            double = (loads[:,:2].sum(axis=1)>20.) & (loads[:,2:].sum(axis=1)>20.)
            self.assertEqual(window['both_loaded_ms'],double.sum()*20)
            for axle in ('front','rear'):
                self.assertLessEqual(window[axle+'_longest_unloaded_ms'],window[axle+'_unloaded_ms'])
            for name,stats in report['attitude'].items():
                values = np.abs([r[name] for r in rows])
                self.assertEqual(stats['tick'],np.argmax(values))
                self.assertEqual(stats['outside_ms'],20*sum(values[:-1]>=stats['limit']))
                self.assertAlmostEqual(stats['peak'],rows[stats['tick']][name])
        frames,delays = replay.schedule(list(replay.CASES).index(key),scene)
        self.assertEqual(frames[-1][0]['tick'],scene['ticks'])
        self.assertEqual(len(frames),len(delays))
        self.assertTrue(all(d>0 and d%10==0 for d in delays))
        self.assertTrue(set(scene['shots'].values()).issubset(f[0]['tick'] for f in frames))

    def test_native_stall(self):
        mac = replay.paired(replay.Encoder(),'mac',*replay.native())
        self.assertEqual(mac['front'],0)
        self.assertEqual(mac['clock'],[])
        self.assertEqual(mac['shots']['failure'],1467)
        self.assertEqual(mac['shots']['pitch'],1021)
        self.assertEqual(mac['shots']['yaw'],362)
        self.assertLess(mac['clips'][1]['report']['advance_2_5_m'],.04)
        self.check_scene(mac)

    def test_matching_platform_reports(self):
        self.assertEqual(set(self.metrics['cases']),set(replay.CASES))
        for key,(name,seed,speed) in replay.CASES.items():
            case = self.metrics['cases'][key]
            a,b = case['current'],case['previous']
            for report in (a,b):
                trial = report['audit']
                self.assertEqual((trial['name'],trial['seed'],trial['speed']),(name,seed,speed))
                self.assertEqual(trial.get('switches',[]),[list(s) for s in replay.SCHEDULES[key]])
                for axle,j in [('front',case['front']),('rear',case['front']+2)]:
                    timing = report['approach'][axle]
                    event = next(e for e in trial['events'] if e['piece']==case['focus'] and e['leg']==j)
                    self.assertEqual(event['early'],timing['early'])
                    self.assertEqual(event['crossed'],timing['crossed'])
            self.assertEqual(a['audit']['layout'],b['audit']['layout'])
            self.assertEqual(b['audit']['terminal'],'finish' if key=='web' else 'stall')
            self.assertFalse(b['audit']['stable'])
            self.assertTrue(a['audit']['stable'])
            self.assertLess(a['audit']['pitch_deg'],12.)
            self.assertEqual(a['attitude']['pitch']['outside_ms'],0)
            if key=='web':
                self.assertGreater(b['audit']['pitch_deg'],12.)
            filename = 'audit.json' if key=='mac' else 'web.json'
            groups = read('support/'+filename)['groups']
            self.assertTrue(any(c['new']==a['audit'] and c['old']==b['audit']
                                for g in groups.values() for c in g['cases']))
            archive = read('tempo/'+filename)['groups']
            self.assertTrue(any(c['new']==b['audit'] for g in archive.values() for c in g['cases']))

    @unittest.skipUnless(os.environ.get('D1_SUPPORT_SITE'),'Set D1_SUPPORT_SITE to test WASM capture')
    def test_wasm_pitch_and_stall(self):
        site = Path(os.environ['D1_SUPPORT_SITE'])
        for name,checksum in replay.hashes(site).items():
            self.assertEqual(checksum,self.metrics[name])
        for key in ('web','cross'):
            scene = replay.paired(replay.Encoder(),key,*replay.browser(site,key))
            self.check_scene(scene)
            if key=='web':
                self.assertEqual(scene['front'],1)
                self.assertEqual(scene['shots']['failure'],575)
                self.assertEqual(scene['shots']['switch'],459)
                self.assertEqual(scene['clock'][:4],[(122,.53),(289,.66),(459,.53),(586,.66)])
            else:
                self.assertEqual(scene['front'],0)
                self.assertEqual(scene['clock'],[])
                self.assertEqual(scene['shots']['failure'],905)
                self.assertEqual(scene['shots']['pitch'],792)
                self.assertEqual(scene['shots']['yaw'],379)
