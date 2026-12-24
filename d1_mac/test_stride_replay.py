"""Cross-check narrated frames and metrics against each platform's simulation."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from . import stride_replay as replay


def read(path):
    return json.loads((replay.HERE/'results'/path).read_bytes())


class StrideReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mac = replay.paired(replay.Encoder(),'mac',*replay.native())
        cls.metrics = read('stride/replay/metrics.json')

    def check_scene(self,scene):
        key = scene['key']
        record = self.metrics['cases'][key]
        self.assertEqual(scene['events'],record['events'])
        self.assertEqual(scene['shots'],record['shots'])
        self.assertEqual(scene['evidence'],record['evidence'])
        self.assertEqual(scene['shots']['failure'],scene['clips'][1]['report']['ticks'])
        self.assertEqual(scene['shots']['failure']-scene['shots']['window'],125)
        self.assertEqual(scene['evidence']['failure']['old'],scene['clips'][1]['rows'][-1])
        for clip,arm in zip(scene['clips'],('current','previous'),strict=True):
            self.assertEqual(clip['report'],record[arm])
            self.assertEqual(len(clip['rows']),clip['report']['ticks']+1)
            for name in ('assist','load','hub','wheel','ahead','lift'):
                data = np.asarray([r[name] for r in clip['rows']])
                self.assertEqual(data.shape[1],2 if name=='assist' else 4)
                self.assertTrue(np.isfinite(data).all())
            for name,j in [('front',1),('rear',3)]:
                approach = clip['report']['approach'][name]
                t = approach['first_tick']
                if t is not None:
                    row = clip['rows'][t]
                    self.assertGreater(row['hub'][j],10.)
                    self.assertGreater(row['lift'][j],.05)
                    self.assertAlmostEqual(approach['first_load_n'],row['load'][j])
                    self.assertGreater(approach['distance_mm'],0.)
                    self.assertLess(approach['distance_mm'],240.)
                t = approach['unloaded_tick']
                if t is not None:
                    self.assertLessEqual(clip['rows'][t]['load'][j],20.)
        frames,delays = replay.schedule(int(key=='web'),scene)
        self.assertEqual(len(frames),len(delays))
        self.assertEqual(frames[-1][0]['tick'],scene['ticks'])
        self.assertTrue(set(scene['shots'].values()).issubset(f[0]['tick'] for f in frames))
        self.assertTrue(all(d%10==0 and d>0 for d in delays))

    def test_native_switches(self):
        self.assertEqual(self.mac['shots']['failure'],581)
        self.assertEqual(self.mac['switches'],replay.speed_changes(.68))
        self.check_scene(self.mac)

    def test_matching_platform_reports(self):
        for key,filename,seed in [('mac','audit',48131),('web','web',48108)]:
            case = self.metrics['cases'][key]
            a,b = case['current'],case['previous']
            self.assertEqual(a['audit']['seed'],seed)
            self.assertEqual(a['audit']['layout'],b['audit']['layout'])
            self.assertEqual(b['audit']['terminal'],'stall')
            self.assertLess(b['advance_2_5_m'],.04)
            self.assertTrue(a['audit']['stable'])
            self.assertTrue(a['approach']['front']['crossed'])
            self.assertIsNone(b['approach']['front']['first_tick'])
            for arm in (a,b):
                for j,leg in [(1,'front'),(3,'rear')]:
                    timing = arm['approach'][leg]
                    event = next(e for e in arm['audit']['events'] if e['piece']==case['focus'] and e['leg']==j)
                    self.assertEqual(event['early'],timing['early'])
                    if event['early']:
                        self.assertGreater(timing['distance_mm'],replay.R*1000.)
            groups = read('stride/'+filename+'.json')['groups']
            self.assertTrue(any(pair['new']==a['audit'] and pair['old']==b['audit']
                                for g in groups.values() for pair in g['cases']))
            history = read('relay/'+filename+'.json')['groups']
            self.assertTrue(any(pair['new']==b['audit'] for g in history.values() for pair in g['cases']))

    @unittest.skipUnless(os.environ.get('D1_STRIDE_SITE'),'Set D1_STRIDE_SITE to a built site for live WASM')
    def test_wasm_trajectory(self):
        site = Path(os.environ['D1_STRIDE_SITE'])
        for name,checksum in replay.hashes(site).items():
            self.assertEqual(checksum,self.metrics[name])
        web = replay.paired(replay.Encoder(),'web',*replay.browser(site))
        self.assertEqual(web['shots']['failure'],499)
        self.check_scene(web)
