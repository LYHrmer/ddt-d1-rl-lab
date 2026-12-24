"""Check five synchronized Flow replays against Range, real WASM and the audits."""
import json
import math
import os
from pathlib import Path
import unittest

import numpy as np

from . import flow_replay as replay

ROOT = replay.HERE/'results/flow'


class FlowReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = json.loads((ROOT/'replay/metrics.json').read_bytes())

    def test_archives(self):
        self.assertEqual(set(self.metrics['cases']),set(replay.CASES))
        self.assertEqual(self.metrics['sample_ms'],20)
        for key,case in self.metrics['cases'].items():
            with self.subTest(key=key):
                a,b = case['current'],case['previous']
                self.assertEqual(case['platform'],'WASM')
                self.assertEqual(b['audit'],replay.historical(key))
                self.assertIn(dict(new=a['audit'],old=b['audit']),replay.trials(ROOT,key))
                self.assertEqual(a['audit']['layout'],b['audit']['layout'])
                self.assertEqual(b['audit']['stable'],key=='track24')
                self.assertEqual(b['audit']['terminal'],'finish' if key=='track24' else 'stall')
                self.assertEqual(a['audit']['targets'],b['audit']['targets'])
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
                self.assertEqual(a['handoff']['start_s'],b['handoff']['start_s'])
                self.assertEqual(a['handoff']['stop_s'],b['handoff']['stop_s'])
                if key.startswith('speed'):
                    self.assertEqual(a['fourth_stone']['start_s'],b['fourth_stone']['start_s'])
                    self.assertEqual(a['fourth_stone']['stop_s'],b['fourth_stone']['stop_s'])

    def test_range_markers(self):
        for key,tick in dict(speed6075=894,speed6175=879,speed6325=864,split23=651,track24=738).items():
            case = self.metrics['cases'][key]
            shot = 'deviation' if key=='track24' else 'failure'
            self.assertEqual(case['shots'][shot],tick)
            self.assertEqual(case['evidence'][shot]['time_s'],tick*20/1000)
            prev = case['previous']
            if key=='track24':
                self.assertEqual(case['clock'][:4],[[122,.53],[289,.66],[459,.53],[586,.66]])
                self.assertEqual(prev['attitude']['y']['tick'],tick)
                self.assertAlmostEqual(prev['audit']['max_y_m'],.1063762)
                self.assertAlmostEqual(prev['audit']['speed_rmse'],.2795986)
            else:
                self.assertEqual(prev['ticks'],tick)
                self.assertEqual(replay.WINDOWS[key],(tick-125,tick))
                self.assertLess(prev['advance_2_5_m'],.04)
                self.assertAlmostEqual(prev['advance_2_5_m'],case['evidence'][shot]['old']['progress'])
                if key.startswith('speed'):
                    self.assertEqual(case['clock'],[])
                else:
                    self.assertEqual(case['clock'][:4],[[128,.55],[287,.64],[456,.55],[585,.64]])
                    self.assertFalse(prev['approach']['rear']['crossed'])

    def test_velocity_follows_integrated_command(self):
        # Switching at tick 50 affects the state at tick 51. The scorer
        # excludes the first second, but includes the state at tick 50.
        rows = [dict(x=t*.02) for t in range(130)]
        frames = [dict(vx=.5 if t<51 else .65) for t in range(len(rows))]
        audit = dict(speed=.5,min_mps=.5,mean_mps=(.5+79*.65)/80,
                     speed_rmse=math.sqrt(79*.05**2/80))
        replay.tracking(rows,frames,audit,[(50,.6)])
        self.assertIsNone(rows[49]['rmse'])
        self.assertEqual(rows[50]['rmse'],0.)
        self.assertAlmostEqual(rows[51]['error'],.05)
        self.assertAlmostEqual(rows[126]['progress'],2.5)

    def check_scene(self,key,scene,traces):
        record = self.metrics['cases'][key]
        for field in ('seed','platform','focus','front','events','shots','evidence'):
            self.assertEqual(scene[field],record[field])
        self.assertEqual([list(x) for x in scene['clock']],record['clock'])
        for clip,arm,tag in zip(scene['clips'],('current','previous'),('new','old'),strict=True):
            report,rows = clip['report'],clip['rows']
            self.assertEqual(report,record[arm])
            self.assertEqual(len(rows),report['ticks']+1)
            for label,t in scene['shots'].items():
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
            begin,end = replay.WINDOWS[key]
            end = min(end,*(len(c['rows'])-1 for c in scene['clips']))
            window = report['handoff']
            self.assertAlmostEqual(window['progress_m'],rows[end]['x']-rows[begin]['x'])
            vx = np.array([r['vx'] for r in traces[tag]])
            target = np.full_like(vx,scene['request'])
            for tick,speed in scene['clock']:
                target[tick+1:] = speed
            err = vx-target
            np.testing.assert_array_equal(err,[r['error'] for r in rows])
            self.assertAlmostEqual(np.sqrt(np.mean(err[50:]**2)),report['audit']['speed_rmse'],places=6)
            self.assertAlmostEqual(np.sqrt(np.mean(err[begin+1:end+1]**2)),window['speed_rmse'])
            self.assertEqual(window['below_005_mps_ms'],20*sum(vx[begin+1:end+1]<.05))
            x = np.array([r['x'] for r in rows])
            progress = x[50:]-x[:-50]
            motion = report['propulsion']
            self.assertAlmostEqual(motion['rollback_m'],-np.minimum(0.,np.diff(x)).sum())
            self.assertAlmostEqual(motion['slowest_1s_m'],progress.min())
            self.assertEqual(motion['begin_tick'],np.argmin(progress))
            self.assertEqual(motion['end_tick'],np.argmin(progress)+50)
            loads = np.array([r['load'] for r in rows[begin:end]])
            self.assertEqual(window['per_wheel_unloaded_ms'],(np.sum(loads<=20.,axis=0)*20).tolist())
            for name,stats in report['attitude'].items():
                values = np.abs([r[name] for r in rows])
                self.assertEqual(stats['tick'],np.argmax(values))
                self.assertEqual(stats['outside_ms'],20*sum(values[:-1]>=stats['limit']))
                self.assertAlmostEqual(stats['peak'],rows[stats['tick']][name])
        frames,delays = replay.schedule(list(replay.CASES).index(key),scene)
        stamps = [f[0]['tick'] for f in frames]
        self.assertEqual(stamps,sorted(set(stamps)))
        self.assertEqual((stamps[0],stamps[-1]),(0,scene['ticks']))
        self.assertEqual(len(frames),len(delays))
        self.assertTrue(all(d>0 and d%10==0 for d in delays))
        self.assertTrue(set(scene['shots'].values()).issubset(stamps))

    @unittest.skipUnless(os.environ.get('D1_FLOW_SITE'),'Set D1_FLOW_SITE to recapture WASM')
    def test_wasm_traces(self):
        site = Path(os.environ['D1_FLOW_SITE'])
        for name,checksum in replay.hashes(site).items():
            self.assertEqual(checksum,self.metrics[name])
        enc = replay.Encoder()
        for key in replay.CASES:
            with self.subTest(key=key):
                reports,traces = replay.browser(site,key)
                self.check_scene(key,replay.paired(enc,key,reports,traces),traces)
